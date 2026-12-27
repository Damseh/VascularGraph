"""TIFF in its many forms: ImageJ, OME, Zeiss LSM, BigTIFF and plain stacks."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np

from .base import Slices, Volume, build

_AXES = {"I": "z", "Q": "z"}  # tifffile's names for an axis of unknown meaning


def _ome(t, series):
    """Spacing, unit and channel names of each image of an OME-TIFF."""
    out = []
    for image in ET.fromstring(t.ome_metadata).iter():
        if not image.tag.endswith("}Pixels"):
            continue
        spacing = [image.get(f"PhysicalSize{a}") for a in "XYZ"]
        units = [image.get(f"PhysicalSize{a}Unit", "µm") for a in "XYZ"]
        if None in spacing or len(set(units)) > 1:
            spacing = None
        names = [c.get("Name") or "" for c in image if c.tag.endswith("}Channel")]
        out.append((spacing and [float(s) for s in spacing], units[0], names))
    return out if len(out) == len(series) else [(None, "", [])] * len(series)


def _imagej(t, page):
    ij = t.imagej_metadata or {}
    # only an ImageJ stack states the slice distance; without it the spacing counts as unknown
    spacing, unit = None, ""
    if ij.get("spacing") and ij.get("unit") not in (None, "", "pixel"):
        res = [page.tags[n].value if n in page.tags else None for n in ("XResolution", "YResolution")]
        if all(r and r[0] for r in res):
            spacing, unit = [r[1] / r[0] for r in res] + [abs(float(ij["spacing"]))], ij["unit"]
    return spacing, unit


def tiff(path, want) -> Volume:
    import tifffile

    t = tifffile.TiffFile(path)
    lazy = False
    try:
        if not len(t.pages):
            raise ValueError(f"{path.name} is damaged: it holds no images")
        page = t.pages[0]
        every = list(t.series)[: 1 if t.is_lsm else None]  # an LSM file also holds previews
        details = _ome(t, every) if t.is_ome and t.ome_metadata else [(None, "", [])] * len(every)
        # previews and labels are flat, so an image that is a stack is preferred
        stacks = [k for k, s in enumerate(every) if math.prod(s.shape) > math.prod(s.keyframe.shape)]
        stacks = stacks or list(range(len(every)))
        if len(stacks) > 1:
            names = [f"{every[k].name} {' x '.join(map(str, every[k].shape))}" for k in stacks]
            k = stacks[want.pick("image", names, path.name)]
        else:
            k = stacks[0]
        series, (spacing, unit, names) = every[k], details[k]
        if t.is_lsm:
            m = t.lsm_metadata
            spacing, unit = [m[f"VoxelSize{a}"] * 1e6 for a in "XYZ"], "um"
            names = [n for n in m.get("ChannelColors", {}).get("ColorNames", [])]
        elif not t.is_ome:
            spacing, unit = _imagej(t, page)
        axes = "".join(_AXES.get(a, a.lower()) for a in series.axes)
        if len(set(axes)) != len(axes):
            raise ValueError(
                f"{path.name}: the order of its axes is not clear ({series.shape}, {series.axes})"
            )
        shape, dtype = series.shape, np.dtype(series.dtype)
        info = dict(want=want, spacing=spacing, unit=unit, channels=names)
        offset = series.dataoffset if dtype.kind != "b" else None
        if offset is not None:
            dtype = dtype.newbyteorder(t.byteorder)
            data = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape)
            return build(path.name, data, axes, **info)
        lazy = axes[-2:] == "yx" and len(series) == math.prod(shape[:-2]) and None not in series.pages
        try:
            if lazy:  # decode one page at a time
                flat = Slices((len(series), *shape[-2:]), dtype, lambda i: series.pages[i].asarray())
                return build(path.name, _Pages(flat, shape), axes, **info)
            return build(path.name, series.asarray(), axes, **info)
        except (ValueError, KeyError) as e:
            if "imagecodecs" in str(e):
                raise ImportError(
                    f"{path.name} uses a compression that needs one more package: pip install imagecodecs"
                ) from e
            raise
    finally:
        t.close()


class _Pages:
    """The pages of a file, seen as an array with more axes in front."""

    def __init__(self, flat, shape):
        self.flat, self.shape, self.dtype = flat, shape, flat.dtype

    def __getitem__(self, index):
        numbers = np.arange(self.flat.shape[0]).reshape(self.shape[:-2])[tuple(index[:-2])]
        pages = [self.flat._get(int(i))[tuple(index[-2:])] for i in numbers.reshape(-1)]
        return np.stack(pages).reshape(*numbers.shape, *pages[0].shape)
