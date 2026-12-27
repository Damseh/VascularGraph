"""Files of microscope makers: Zeiss, Nikon, Leica and Olympus / Evident."""

from __future__ import annotations

import re

from .base import Volume, build, needs

_NEW = "3.12"  # the first Python with a current version of these readers


def _described(name, image, want, names=(), index=None) -> Volume:
    """Build from an image that knows its axes, coordinate steps and units (czifile, oirfile)."""
    axes = [str(d).lower() for d in image.dims]
    if any(len(a) != 1 for a in axes):
        raise ValueError(f"{name}: its axes {image.dims} are not supported")
    steps, units = image.coord_scales, image.coord_units
    spacing = [steps.get(a) for a in "XYZ"]
    unit = {units.get(a) for a in "XYZ"}
    if len(unit) > 1:
        spacing, unit = None, {""}
    return build(name, image.asarray(), "".join(axes), want, spacing, unit.pop() or "", names)


def zeiss(path, want) -> Volume:
    czifile = needs("czifile", path.name, python=_NEW)
    if not hasattr(czifile.CziFile, "scenes"):
        raise ImportError(f"{path.name}: .czi files need Python {_NEW} or newer")
    with czifile.CziFile(path) as f:
        scenes = list(f.scenes.values())
        names = [f"{s.name} {' x '.join(map(str, s.shape))}" for s in scenes]
        scene = scenes[want.pick("image", names, path.name) if len(scenes) > 1 else 0]
        return _described(path.name, scene, want, list(scene.channels or ()))


def nikon(path, want) -> Volume:
    nd2 = needs("nd2", path.name)
    with nd2.ND2File(path) as f:
        letters = {"P": "p", "T": "t", "C": "c", "Z": "z", "Y": "y", "X": "x", "S": "s"}
        axes = "".join(letters.get(a, "?") for a in f.sizes)
        data = f.to_dask()
        if f.sizes.get("P", 1) > 1:
            where = axes.index("p")
            data = data[(slice(None),) * where + (want.pick("image", [""] * f.sizes["P"], path.name),)]
            axes = axes.replace("p", "")
        size = f.voxel_size()
        channels = [c.channel.name for c in f.metadata.channels or ()] if f.metadata else []
        return build(path.name, _Dask(data), axes, want, [size.x, size.y, size.z], "um", channels)


class _Dask:
    def __init__(self, data):
        self.data, self.shape, self.dtype = data, data.shape, data.dtype

    def __getitem__(self, index):
        return self.data[index].compute(scheduler="synchronous")


def leica(path, want) -> Volume:
    liffile = needs("liffile", path.name)
    with liffile.LifFile(path) as f:
        images = [
            i for i in f.images if i.sizes.get("Z", 1) > 1 or (want.time == "z" and i.sizes.get("T", 1) > 1)
        ]
        if not images:
            raise ValueError(f"{path.name} holds no volume, only flat images")
        names = [getattr(i, "path", i.name) for i in images]
        image = images[want.pick("image", names, path.name) if len(images) > 1 else 0]
        spacing = []
        for a in "XYZ":
            at = image.coords.get(a, ())
            spacing.append(abs(float(at[-1] - at[0])) / (len(at) - 1) * 1e6 if len(at) > 1 else None)
        axes = "".join(str(d).lower() if len(str(d)) == 1 else "?" for d in image.dims)
        return build(path.name, image.asarray(), axes, want, spacing, "um")


def olympus_oir(path, want) -> Volume:
    oirfile = needs("oirfile", path.name, python=_NEW)
    with oirfile.OirFile(path) as f:
        return _described(path.name, f, want, list(f.channels or ()))


def _number(value) -> float:
    """Numbers written with a decimal comma arrive as text, such as '211,761.0' for 211.761."""
    if isinstance(value, str) and (m := re.fullmatch(r"\s*(-?\d+),(\d+?)(?:\.0)?\s*", value)):
        return float(f"{m[1]}.{m[2]}")
    return float(value)


def olympus_oib(path, want) -> Volume:
    oiffile = needs("oiffile", path.name)
    with oiffile.OifFile(str(path)) as f:
        series = f.series[0]
        axes = str(getattr(series, "dims", None) and "".join(series.dims) or series.axes).lower()
        data = f.asarray()
        axes = axes if len(axes) == data.ndim else axes + "yx"
        main = f.mainfile
        spacing, units = {}, {}
        for k in range(8):
            a = main.get(f"Axis {k} Parameters Common", {})
            code, n = str(a.get("AxisCode", "")).lower(), int(a.get("MaxSize") or 0)
            if code not in ("x", "y", "z") or n < 2:
                continue
            length = abs(_number(a["EndPosition"]) - _number(a["StartPosition"]))
            spacing[code] = length / (n - 1 if code == "z" else n)
            units[code] = a.get("PixUnit") or a.get("UnitName")
        in_um = {"nm": 1e-3, "um": 1.0, "mm": 1e3}
        steps = [spacing[a] * in_um[units[a]] if a in spacing and units[a] in in_um else None for a in "xyz"]
        return build(path.name, data, axes, want, steps, "um")
