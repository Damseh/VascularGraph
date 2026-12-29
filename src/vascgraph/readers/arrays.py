"""Array files: OME-Zarr, Imaris, HDF5, MATLAB, NumPy and MINC."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path

import numpy as np

from .base import Volume, build, needs, towards_head

# --- OME-Zarr


def _scale(transforms, n) -> list[float]:
    """The scale of a list of coordinate transformations, for n axes."""
    out = [1.0] * n
    for t in transforms or ():
        if t.get("type") == "sequence":
            step = _scale(t.get("transformations"), n)
        elif t.get("type") == "scale" and "scale" in t:
            step = t["scale"]
        elif t.get("type") in ("translation", "identity", "scale"):
            continue
        else:
            raise ValueError(f"OME-Zarr transformation {t.get('type')!r} is not supported")
        out = [a * float(b) for a, b in zip(out, step, strict=True)]
    return out


def _multiscales(group):
    attrs = dict(group.attrs)
    return attrs.get("ome", attrs).get("multiscales"), attrs.get("ome", attrs).get("omero", {})


def _zarr_images(group, prefix="", depth=3):
    """Paths of the images inside a group, for files that hold several."""
    if _multiscales(group)[0]:
        return [prefix]
    if depth == 0:
        return []
    return [
        p for k, g in sorted(group.groups()) for p in _zarr_images(g, f"{prefix}/{k}".strip("/"), depth - 1)
    ]


def _zarr(store, name, want) -> Volume:
    zarr = needs("zarr", name)
    try:
        root = zarr.open(store, mode="r")
    except Exception as e:
        hint = ""
        if int(zarr.__version__.split(".")[0]) < 3:
            hint = ". Newer OME-Zarr files (0.5 and up) need Python 3.11 or newer"
        raise ValueError(f"{name} does not open as a Zarr volume ({e}){hint}") from e
    if hasattr(root, "shape"):  # a bare array, without a description
        if len(root.shape) != 3:
            raise ValueError(
                f"{name}: a Zarr array of shape {root.shape} without OME-Zarr description is not clear"
            )
        return build(name, root, "zyx", want)
    images = _zarr_images(root)
    if not images:
        arrays = [k for k, a in sorted(root.arrays()) if len(a.shape) == 3]
        if not arrays:
            raise ValueError(f"{name} holds no OME-Zarr image")
        k = want.pick("image", arrays, name) if len(arrays) > 1 else 0
        return build(name, root[arrays[k]], "zyx", want)
    image = images[want.pick("image", images, name) if len(images) > 1 else 0]
    group = root[image] if image else root
    many, omero = _multiscales(group)
    m = many[0]
    levels = m["datasets"]
    if len(levels) > 1:
        want.used.add("level")
    if want.level and want.level >= len(levels):
        raise ValueError(f"{name} has no level {want.level}; the levels run from 0 to {len(levels) - 1}")
    data = group[levels[want.level]["path"]]
    n = len(data.shape)
    axes = m.get("axes")
    if axes is None and m.get("coordinateSystems"):  # 0.6
        target = [t.get("output") for t in levels[0].get("coordinateTransformations", ())]
        target = [t.get("name") if isinstance(t, dict) else t for t in target]
        systems = m["coordinateSystems"]
        axes = next((s for s in systems if s["name"] in target), systems[0])["axes"]
    if axes is None:  # before 0.3
        axes = list("tczyx")[-n:]
    axes = [a if isinstance(a, dict) else {"name": a} for a in axes]
    letters = "".join(a["name"].lower()[:1] for a in axes)
    scale = _scale(levels[want.level].get("coordinateTransformations"), n)
    if m.get("axes") is not None or m.get("coordinateSystems") is None:
        scale = [a * b for a, b in zip(scale, _scale(m.get("coordinateTransformations"), n), strict=True)]
    known = bool(levels[want.level].get("coordinateTransformations"))
    where = [letters.find(a) for a in "xyz"]
    if min(where) < 0:
        raise ValueError(f"{name} holds no volume; its axes are {', '.join(a['name'] for a in axes)}")
    units = {axes[k].get("unit") for k in where}
    if len(units) > 1:
        raise ValueError(f"{name} gives its axes in different units: {units}")
    channels = [c.get("label") or "" for c in omero.get("channels", ())]
    return build(
        name, data, letters, want, [scale[k] for k in where] if known else None, units.pop() or "", channels
    )


def is_zarr(folder: Path) -> bool:
    return any((folder / n).is_file() for n in ("zarr.json", ".zattrs", ".zgroup", ".zarray"))


def zarr_folder(path, want) -> Volume:
    return _zarr(str(path), path.name, want)


def zarr_zip(path, want) -> Volume:
    zarr = needs("zarr", path.name)
    with closing(zarr.storage.ZipStore(str(path), mode="r")) as store:
        return _zarr(store, path.name, want)


# --- HDF5


def _text(value) -> str:
    """Imaris keeps text as arrays of single letters."""
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, np.ndarray):
        return b"".join(np.asarray(value, "S").reshape(-1).tolist()).decode("utf-8", "replace")
    return str(value)


def _open_hdf5(path):
    return needs("h5py", path.name).File(path, "r")


def _read_hdf5(build_it, name):
    try:
        return build_it()
    except OSError as e:
        if "filter" in str(e) or "plugin" in str(e):
            raise ImportError(
                f"{name} uses a compression that needs one more package: pip install hdf5plugin, "
                "then import hdf5plugin before reading"
            ) from e
        raise


def imaris(path, want) -> Volume:
    with _open_hdf5(path) as f:
        info = f["DataSetInfo"]
        levels = sorted(f["DataSet"], key=lambda k: int(k.split()[-1]))
        if len(levels) > 1:
            want.used.add("level")
        if want.level >= len(levels):
            raise ValueError(
                f"{path.name} has no level {want.level}; the levels run from 0 to {len(levels) - 1}"
            )
        level = f["DataSet"][levels[want.level]]
        times = sorted(level, key=lambda k: int(k.split()[-1]))
        t = want.pick("time", [""] * len(times), path.name) if len(times) > 1 else 0
        group = level[times[t]]
        channels = sorted((k for k in group if k.startswith("Channel")), key=lambda k: int(k.split()[-1]))
        names = [_text(info[k].attrs.get("Name", b"")) if k in info else "" for k in channels]
        c = want.pick("channel", names, path.name) if len(channels) > 1 else 0
        group = group[channels[c]]
        data = group["Data"]
        # the stored block is padded; the true size is in the attributes
        size = [int(_text(group.attrs[f"ImageSize{a}"])) for a in "ZYX"]
        size = [min(a, b) for a, b in zip(size, data.shape, strict=True)]
        image = info["Image"].attrs
        spacing = None
        if "ExtMax2" in image:
            extent = [
                abs(float(_text(image[f"ExtMax{k}"])) - float(_text(image[f"ExtMin{k}"]))) for k in range(3)
            ]
            spacing = [e / n for e, n in zip(extent, size[::-1], strict=True)]
        source = _Part(data, size)
        return _read_hdf5(
            lambda: build(path.name, source, "zyx", want, spacing, _text(image.get("Unit", b"um"))), path.name
        )


class _Part:
    """The first voxels of a larger array."""

    def __init__(self, data, size):
        self.data, self.shape, self.dtype = data, tuple(size), data.dtype
        self.chunks = data.chunks

    def __getitem__(self, index):
        cut = [
            slice(*i.indices(n)) if isinstance(i, slice) else i
            for i, n in zip(index, self.shape, strict=True)
        ]
        return self.data[tuple(cut)]


class _Unsigned:
    """BigDataViewer keeps unsigned voxels under a signed type."""

    def __init__(self, data):
        self.data, self.shape, self.chunks, self.dtype = data, data.shape, data.chunks, np.dtype("u2")

    def __getitem__(self, index):
        return self.data[index].astype("u2")


def _arrays_in(f):
    """All arrays of an HDF5 file that can hold a volume."""
    found = {}

    def look(name, item):
        shape = getattr(item, "shape", None) or ()
        if sum(n > 1 for n in shape) >= 3 and item.dtype.kind in "biuf":
            found[name] = item

    f.visititems(look)
    return found


def _letters(name, shape, labels=()):
    """Guess the axes of an array without description: volumes, with channels first or last."""
    labels = [_text(s).lower()[:1] for s in labels]
    if len(labels) == len(shape) and {"z", "y", "x"} <= set(labels):
        return "".join(labels)
    letters = {3: "zyx", 4: "zyxc" if shape[-1] <= 4 < shape[0] else "czyx", 5: "tczyx"}.get(len(shape))
    if letters is None:
        raise ValueError(f"{name}: an array of shape {shape} is not a volume")
    return letters


def hdf5(path, want) -> Volume:
    with _open_hdf5(path) as f:
        if "DataSetInfo" in f and "DataSet" in f:
            return imaris(path, want)
        if "minc-2.0" in f:
            return minc(path, want)
        found = _arrays_in(f)
        viewer = {k: v for k, v in found.items() if k.endswith("/0/cells")}  # BigDataViewer, full size
        found = viewer or found
        if not found:
            raise ValueError(f"{path.name} holds no volume")
        names = list(found)
        key = names[want.pick("image", names, path.name) if len(names) > 1 else 0]
        data = found[key]
        labels = [d.label for d in data.dims]
        if not all(labels):
            try:  # ilastik keeps {"axes": [{"key": "z", ...}, ...]}
                labels = [a["key"] for a in json.loads(_text(data.attrs["axistags"]))["axes"]]
            except (KeyError, ValueError, TypeError):
                labels = []
        letters = _letters(path.name, data.shape, labels)
        spacing = data.attrs.get("element_size_um")  # z, y, x; Fiji and ilastik write it
        spacing = None if spacing is None or len(spacing) != 3 else [float(s) for s in spacing[::-1]]
        source = _Unsigned(data) if viewer and data.dtype == np.dtype("i2") else data
        return _read_hdf5(lambda: build(path.name, source, letters, want, spacing, "um"), path.name)


# --- MATLAB, whose arrays have axes y, x, z


def matlab(path, want) -> Volume:
    with open(path, "rb") as f:
        new = b"MATLAB 7.3" in f.read(128)
    if new:
        with _open_hdf5(path) as f:
            found = {k: v for k, v in _arrays_in(f).items() if not k.startswith("#")}
            key, letters = _matlab_choice(path, want, {k: v.shape[::-1] for k, v in found.items()})
            return build(path.name, found[key], letters[::-1], want)
    io = needs("scipy.io", path.name, "scipy")
    shapes = {
        k: s
        for k, s, kind in io.whosmat(path)
        if kind not in ("cell", "struct", "char", "object", "function")
    }
    key, letters = _matlab_choice(path, want, {k: s for k, s in shapes.items() if sum(n > 1 for n in s) >= 3})
    data = io.loadmat(path, variable_names=[key])[key]
    return build(path.name, data, letters, want)


def _matlab_choice(path, want, shapes):
    if not shapes:
        raise ValueError(f"{path.name} holds no volume: none of its variables has three dimensions")
    names = list(shapes)
    key = names[want.pick("image", names, path.name) if len(names) > 1 else 0]
    letters = {3: "yxz", 4: "yxzc", 5: "yxzct"}.get(len(shapes[key]))
    if letters is None:
        raise ValueError(f"{path.name}: {key} has {len(shapes[key])} dimensions")
    return key, letters


# --- NumPy


def numpy_file(path, want) -> Volume:
    if path.name.lower().endswith(".npy"):
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        return build(path.name, a, _letters(path.name, a.shape), want)
    with np.load(path, allow_pickle=False) as f:
        names = []
        for k in f.files:
            with f.zip.open(f"{k}.npy") as header:  # the shape, without reading the voxels
                version = np.lib.format.read_magic(header)
                read = getattr(np.lib.format, f"read_array_header_{version[0]}_0")
                shape, _, dtype = read(header)
            if len(shape) >= 3 and dtype.kind in "biuf":
                names.append(k)
        if not names:
            raise ValueError(f"{path.name} holds no volume")
        a = f[names[want.pick("image", names, path.name) if len(names) > 1 else 0]]
    return build(path.name, a, _letters(path.name, a.shape), want)


# --- MINC


def minc(path, want) -> Volume:
    nibabel = needs("nibabel", path.name)
    image = (
        nibabel.load(path) if path.name.lower().endswith(".mnc") else nibabel.Minc2Image.from_filename(path)
    )
    shape = image.shape
    affine = np.asarray(image.affine)[:3, :3]
    letters = []
    for k in range(3):  # the world axis that each stored axis follows most closely
        free = [a for a in range(3) if "xyz"[a] not in letters]
        letters.append("xyz"[max(free, key=lambda a: abs(affine[a, k]))])
    step = dict(zip(letters, np.linalg.norm(affine, axis=0), strict=True))
    names = "".join(letters) + "t" * (len(shape) - 3)
    data = np.asarray(image.dataobj, dtype="f4")  # the values are scaled slice by slice
    v = build(path.name, data, names, want, [step[a] for a in "xyz"], "mm")
    v._head = towards_head(affine[:, [letters.index(a) for a in "xyz"]])
    return v
