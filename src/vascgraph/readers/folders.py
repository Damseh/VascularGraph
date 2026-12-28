"""Folders and ZIP files: DICOM series, OME-Zarr, or one image for each slice."""

from __future__ import annotations

import re
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import arrays, dicom
from .base import Slices, Volume, _check_room, build, drop, keep_with, needs, temporary_folder

_IMAGES = {
    ".tif": "tiff", ".tiff": "tiff", ".png": "png", ".bmp": "bmp", ".jpg": "jpeg8", ".jpeg": "jpeg8",
    ".jp2": "jpeg2k", ".j2k": "jpeg2k",
}  # fmt: skip


def _slice(path: Path) -> np.ndarray:
    kind = _IMAGES[path.suffix.lower()]
    if kind == "tiff":
        import tifffile

        a = tifffile.imread(path)
    else:
        a = getattr(needs("imagecodecs", path.name), f"{kind}_decode")(path.read_bytes())
    a = np.asarray(a)
    if a.ndim == 3 and a.shape[-1] in (2, 3, 4):
        colours = a[..., :3] if a.shape[-1] > 2 else a[..., :1]
        if (colours == colours[..., :1]).all():  # a grey image saved with colours
            a = colours[..., 0]
    return a


def _pixel_size(folder: Path):
    """The voxel size from the log that Bruker SkyScan scanners put beside the slices, in micrometres."""
    for log in sorted(folder.glob("*.log")):
        text = log.read_text("latin-1")
        found = dict(re.findall(r"^\s*((?:Image )?Pixel Size) \(um\)\s*=\s*([\d.]+)", text, re.M | re.I))
        if found:
            size = float(found.get("Pixel Size") or next(iter(found.values())))
            return (size, size, size)
    return None


def _stack(files: list[Path], name: str, want) -> Volume:
    """One image for each slice. The number at the end of a file name gives the order."""
    runs = defaultdict(list)
    for p in files:
        m = re.fullmatch(r"(.*?)(\d+)(\D*)", p.stem)
        key = (p.parent, m[1], m[3], p.suffix.lower()) if m else (p.parent, p.stem, "", p.suffix.lower())
        runs[key].append((int(m[2]) if m else 0, p))
    runs = {k: [p for _, p in sorted(v)] for k, v in runs.items() if len(v) > 1}
    if not runs:
        raise ValueError(f"{name}: the slices need numbers in their file names, such as slice_001.tif")
    keys = list(runs)
    k = 0
    if len(keys) > 1:
        names = [f"{key[0].name}/{key[1]}#{key[2]}{key[3]}, {len(runs[key])} slices" for key in keys]
        k = want.pick("image", names, name)
    chosen = runs[keys[k]]
    first = _slice(chosen[0])
    if first.ndim == 3 and first.shape[-1] in (3, 4):
        flat = Slices((len(chosen), *first.shape), first.dtype, lambda i: _same(chosen[i], first))
        return build(name, flat, "zyxs", want, _pixel_size(keys[k][0]), "um")
    if first.ndim != 2:
        raise ValueError(
            f"{chosen[0].name} has shape {first.shape}, but one flat image for each slice is needed"
        )
    source = Slices((len(chosen), *first.shape), first.dtype, lambda i: _same(chosen[i], first))
    return build(name, source, "zyx", want, _pixel_size(keys[k][0]), "um")


def _same(path, first):
    a = _slice(path)
    if a.shape != first.shape and a.ndim == 2 and first.ndim == 3:  # grey by chance, such as an empty slice
        a = np.repeat(a[..., None], first.shape[-1], -1)
    if a.shape != first.shape or a.dtype != first.dtype:
        raise ValueError(
            f"{path.name} is {a.shape} {a.dtype}, but the first slice is {first.shape} {first.dtype}"
        )
    return a


def folder(path, want, name="") -> Volume:
    from ..io import _READERS, _open

    name = name or path.name
    if arrays.is_zarr(path):
        return arrays.zarr_folder(path, want)
    files = [p for p in sorted(path.rglob("*")) if p.is_file() and not p.name.startswith((".", "__MACOSX"))]
    files = [p for p in files if "__MACOSX" not in p.parts]
    stores = sorted(
        {p for f in files for p in f.relative_to(path).parents if p.name.lower().endswith(".zarr")}
    )
    stores = [s for s in stores if not any(a.name.lower().endswith(".zarr") for a in s.parents)]
    if not stores:  # a Zarr volume inside one plain folder
        stores = [p.relative_to(path) for p in path.iterdir() if p.is_dir() and arrays.is_zarr(p)]
    if stores:
        k = want.pick("image", [str(s) for s in stores], name) if len(stores) > 1 else 0
        return arrays.zarr_folder(path / stores[k], want)
    # files that hold a volume by themselves; an .img, .raw or .files part belongs to its header
    parts = tuple(_IMAGES) + (".dcm", ".ima", ".zip", ".img", ".img.gz")
    whole = [
        p for p in files if p.name.lower().endswith(tuple(_READERS)) and not p.name.lower().endswith(parts)
    ]
    if whole:
        k = want.pick("image", [str(p.relative_to(path)) for p in whole], name) if len(whole) > 1 else 0
        return _open(whole[k], want)
    if found := dicom.dicom_files(path):
        return dicom.dicom(found, want, name)
    images = [p for p in files if p.suffix.lower() in _IMAGES]
    tiffs = [p for p in images if _IMAGES[p.suffix.lower()] == "tiff"]
    if tiffs and (len(tiffs) == 1 or _slice(tiffs[0]).ndim > 2 and not _is_colour(tiffs[0])):
        k = want.pick("image", [str(p.relative_to(path)) for p in tiffs], name) if len(tiffs) > 1 else 0
        return _open(tiffs[k], want)
    if images:
        return _stack(images, name, want)
    raise ValueError(f"{name} holds no volume that can be read")


def _is_colour(path):
    a = _slice(path)
    return a.ndim == 3 and a.shape[-1] in (3, 4)


def zipped(path, want) -> Volume:
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if any(n in ("zarr.json", ".zattrs", ".zgroup", ".zarray") for n in names):
            return arrays.zarr_zip(path, want)
        _check_room(tempfile.gettempdir(), sum(i.file_size for i in z.infolist()), path.name)
        out = temporary_folder()
        try:
            z.extractall(out)
            volume = folder(Path(out), want, path.name)
        except zipfile.BadZipFile as e:
            drop(out)
            raise ValueError(f"{path.name} is a damaged ZIP file ({e})") from e
        except BaseException:
            drop(out)
            raise
    volume.name = path.name
    if volume._file and Path(volume._file[0]).is_relative_to(out):
        keep_with(volume, out)  # the voxels are mapped from the unpacked file
    else:
        drop(out)
    return volume
