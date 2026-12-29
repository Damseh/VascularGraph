"""What all readers share: the Volume, the choice of channel or time point, and spacing checks."""

from __future__ import annotations

import errno
import gzip
import math
import mmap
import os
import re
import shutil
import tempfile
import time
import warnings
import weakref
import zlib
from dataclasses import dataclass, field

import numpy as np

_TYPES = ("u1", "i1", "u2", "i2", "u4", "i4", "f4", "f8")
_UNITS = {
    "um": "um µm μm \\u00b5m micron microns micrometer micrometre micrometers micrometres",
    "mm": "mm millimeter millimetre millimeters millimetres",
    "nm": "nm nanometer nanometre nanometers nanometres",
    "cm": "cm centimeter centimetre centimeters centimetres",
    "m": "m meter metre meters metres",
}
_UNIT = {alias: unit for unit, aliases in _UNITS.items() for alias in aliases.split()}
_IN_MEMORY = 1 << 28  # volumes with more bytes than this are unpacked to a temporary file
_MOST_UNEQUAL = 200  # voxel sides that differ by more than this factor are an error in the file


@dataclass(eq=False)
class Volume:
    """A 3D volume with axes z, y, x (slices first).

    ``spacing`` is the voxel size along x, y, z, or None when it is not known.
    """

    data: np.ndarray
    spacing: tuple[float, float, float] | None = None
    unit: str = "voxel"
    name: str = "array"
    _file: tuple[str, int] | None = None  # path and first byte, when data is a whole uncompressed file
    _place: np.ndarray | None = None  # 4 x 4, from voxel x, y, z to the place in the body, when it is known
    _head: tuple[float, float, float] | None = None  # how far x, y, z go towards the head

    def __post_init__(self):
        if self.data.ndim != 3:
            raise ValueError(
                f"expected a 3D volume, got {self.data.ndim} dimensions with shape {self.data.shape}"
            )
        if 0 in self.data.shape:
            raise ValueError(f"the volume is empty: shape {self.data.shape}")
        if self.spacing is not None:
            self.spacing = check_spacing(self.spacing)
        elif self.unit != "voxel":
            self.unit = "voxel"

    def __repr__(self):
        z, y, x = self.data.shape
        space = "spacing unknown"
        if self.spacing:
            space = "spacing " + " x ".join(f"{s:g}" for s in self.spacing) + f" {self.unit}"
        return f"Volume({self.name!r}: {x} x {y} x {z} voxels (x, y, z), {self.data.dtype}, {space})"


TOPS = ("x-", "x+", "y-", "y+", "z-", "z+")  # the side of a volume that is on top in a 3D view
_MM = {"um": 0.001, "nm": 1e-6, "mm": 1, "cm": 10, "m": 1000}


def towards_head(steps) -> tuple[float, float, float]:
    """How far each axis goes towards the head, for a matrix whose columns are the steps along x, y, z in the body."""
    steps = np.asarray(steps, float)[:3, :3]
    return tuple(steps[2] / np.maximum(np.linalg.norm(steps, axis=0), 1e-30))


def top_side(head, unit, height) -> str:
    """The side to draw on top: "z-" is the first slice, and "z+" the last one.

    ``head`` is how far x, y, z go towards the head, from :func:`towards_head`, or None when the file does not say. Then
    the last slice of a body scan is on top, because such scans are counted from the feet, and the first slice of
    any other volume, because microscopes start at the surface and go down. ``height`` is the size along z.
    """
    mm = height * _MM.get(unit, 0)
    if head is not None:
        head = np.asarray(head, float)
        if np.isfinite(head).all() and head.any():
            k = int(np.argmax(np.abs(head)))
            side = "xyz"[k] + ("+" if head[k] > 0 else "-")
            if side != "z+" or not 0 < mm < 5:  # some programs write this for every stack of a microscope
                return side
    return "z+" if mm >= 30 else "z-"


def check_spacing(spacing) -> tuple[float, float, float]:
    try:
        x, y, z = (float(s) for s in spacing)
    except (TypeError, ValueError):
        raise ValueError(f"spacing must be three numbers, x, y, z; got {spacing!r}") from None
    if not all(math.isfinite(s) and s > 0 for s in (x, y, z)):
        raise ValueError(f"spacing must be positive; got {(x, y, z)}")
    return x, y, z


class ChoiceNeeded(ValueError):
    """The file holds several channels, time points or images, and one must be chosen.

    ``option`` is the argument of :func:`read_volume` to use, and ``choices`` are the names to choose from.
    """

    def __init__(self, name: str, option: str, choices: list[str]):
        self.option, self.choices = option, choices
        what = {"channel": "channels", "time": "time points", "image": "images"}[option]
        shown = "; ".join(f"{i}: {c}" if c else str(i) for i, c in enumerate(choices[:12]))
        if not any(choices):
            shown = f"0 to {len(choices) - 1}"
        elif len(choices) > 12:
            shown += "; …"
        text = f"{name} holds {len(choices)} {what} ({shown}). Choose one with {option}="
        if option == "time":
            text += ', or time="z" if they are really the slices of a stack'
        super().__init__(text)


@dataclass
class Want:
    """What the caller chose. Whatever is still None when the reading ends was not needed."""

    channel: int | str | None = None
    time: int | str | None = None
    image: int | str | None = None
    level: int = 0
    used: set[str] = field(default_factory=set)

    def pick(self, option: str, choices: list[str], name: str) -> int:
        """The number of the chosen entry. Raises ChoiceNeeded when there are several and none was chosen."""
        self.used.add(option)
        value = getattr(self, option)
        if value is None:
            if len(choices) == 1:
                return 0
            raise ChoiceNeeded(name, option, choices)
        if isinstance(value, str):
            if choices.count(value) == 1:
                return choices.index(value)
            if not value.isdecimal():
                raise ValueError(f"{name} has no {option} {value!r}; it has {', '.join(choices[:12])}")
        i = int(value)
        if not 0 <= i < len(choices):
            raise ValueError(f"{name} has no {option} {i}; the numbers run from 0 to {len(choices) - 1}")
        return i

    def finish(self, name: str):
        for option in ("channel", "time", "image"):
            if getattr(self, option) not in (None, 0, "0", "z") and option not in self.used:
                raise ValueError(f"{name} does not hold several {option}s, so {option}= does not apply")
        if self.level and "level" not in self.used:
            raise ValueError(f"{name} does not hold smaller copies of the volume, so level= does not apply")


def unit_name(unit: str | None) -> str:
    unit = (unit or "unit").strip()
    return _UNIT.get(unit.lower(), unit)


def clean_spacing(spacing, name: str) -> tuple[float, float, float] | None:
    """The spacing stated by a file, or None, with a warning when it cannot be right."""
    if spacing is None or any(s is None for s in spacing):
        return None
    # six digits, because some headers hold single precision
    s = tuple(float(f"{abs(float(v)):.6g}") for v in spacing)
    if not all(math.isfinite(v) and v > 0 for v in s):
        return None
    if max(s) > _MOST_UNEQUAL * min(s):
        warnings.warn(
            f"{name} states a voxel size of {s[0]:g} x {s[1]:g} x {s[2]:g}, which cannot be right, so it is ignored",
            stacklevel=2,
        )
        return None
    return s


def spacing_and_unit(spacing, unit, name):
    spacing, unit = clean_spacing(spacing, name), unit_name(unit)
    if spacing and unit == "m" and max(spacing) < 1e-3:  # microscopes state metres
        spacing, unit = tuple(float(f"{s * 1e6:.6g}") for s in spacing), "um"
    return spacing, unit


def mapped(path, offset, dtype, size, spacing, unit, name) -> Volume:
    """Map an uncompressed file. size and spacing run x, y, z."""
    x, y, z = (int(s) for s in size)
    if min(x, y, z) < 1:
        raise ValueError(f"{name}: bad volume size {(x, y, z)}")
    if os.path.getsize(path) < offset + x * y * z * dtype.itemsize:
        raise ValueError(f"{name} is shorter than its header says")
    data = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(z, y, x))
    return Volume(data, *spacing_and_unit(spacing, unit, name), name, (os.fspath(path), offset))


class _Owner:
    pass


_owner = _Owner()
_temporary: dict[str, weakref.finalize] = {}


def _sweep(folder):
    """Remove files that earlier runs left behind. Windows keeps a file that is mapped until the program has ended."""
    if os.name != "nt":
        return
    for name in os.listdir(folder):
        path = os.path.join(folder, name)
        try:
            if (
                re.fullmatch(r"vascgraph-\w{8}(\.raw)?", name)
                and os.path.getmtime(path) < time.time() - 86400
            ):
                _remove(path)
        except OSError:
            pass


def _remove(path):
    try:
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
        else:
            os.unlink(path)
    except OSError:
        pass


def _check_room(folder, needed, name):
    free = shutil.disk_usage(folder).free
    if needed > free:
        raise OSError(
            errno.ENOSPC,
            f"{name} needs {needed / 1e9:.1f} GB of temporary space, but {folder} has {free / 1e9:.1f} GB. "
            "Set TMPDIR to a larger disk, or use level= if the file holds smaller copies",
        )


def temporary_file() -> tuple[int, str]:
    """A temporary file, which goes away with the Python process unless a volume takes it over."""
    _sweep(tempfile.gettempdir())
    fd, out = tempfile.mkstemp(prefix="vascgraph-", suffix=".raw")
    _temporary[out] = weakref.finalize(_owner, _remove, out)
    return fd, out


def temporary_folder() -> str:
    _sweep(tempfile.gettempdir())
    out = tempfile.mkdtemp(prefix="vascgraph-")
    _temporary[out] = weakref.finalize(_owner, _remove, out)
    return out


def drop(path: str):
    """Remove a temporary file or folder now."""
    _temporary.pop(path)()


def keep_with(volume: Volume, path: str):
    """Remove a temporary file or folder when the voxels of the volume are no longer in use."""
    # the mapping itself is watched, because Windows removes no file that is still mapped
    a = volume.data
    while isinstance(a, np.ndarray):
        a = a.base
    weakref.finalize(a if isinstance(a, mmap.mmap) else volume, _temporary.pop(path))


def _unpack(path, offset=0) -> str:
    """Decompress gzip or zlib data to a temporary file."""
    fd, out = temporary_file()
    with open(path, "rb") as f, os.fdopen(fd, "wb") as o:
        f.seek(offset)
        start = f.read(2)
        f.seek(offset)
        if start == b"\x1f\x8b":
            with gzip.GzipFile(fileobj=f) as g:
                shutil.copyfileobj(g, o, 1 << 20)
        else:
            z = zlib.decompressobj()
            while chunk := f.read(1 << 20):
                o.write(z.decompress(chunk))
            o.write(z.flush())
            if not z.eof:
                raise EOFError("compressed data ends early")
    return out


def open_data(path, offset, packed, dtype, size, spacing, unit, name, inner=0) -> Volume:
    """Map voxels that start at ``offset``. Packed ones are unpacked from there; ``inner`` bytes are skipped then."""
    if not packed:
        return mapped(path, offset + inner, dtype, size, spacing, unit, name)
    out = _unpack(path, offset)
    try:
        v = mapped(out, inner, dtype, size, spacing, unit, name)
    except BaseException:
        drop(out)
        raise
    keep_with(v, out)
    return v


class Slices:
    """An array that is read slice by slice: ``get(k)`` gives slice k."""

    def __init__(self, shape, dtype, get):
        self.shape, self.dtype, self._get = tuple(shape), np.dtype(dtype), get

    def __getitem__(self, index):
        first, *rest = index
        if isinstance(first, slice):
            return np.stack([self._get(k)[tuple(rest)] for k in range(*first.indices(self.shape[0]))])
        return self._get(first)[tuple(rest)]


def _file_position(a: np.ndarray) -> tuple[str, int] | None:
    """Where the voxels are, if they are one block of an uncompressed file."""
    base = a
    while isinstance(base.base, np.ndarray):
        base = base.base
    if not (isinstance(a, np.memmap) and isinstance(base, np.memmap) and a.flags.c_contiguous and a.filename):
        return None
    start = base.offset if base.filename else None
    if start is None:
        return None
    return os.fspath(a.filename), start + a.ctypes.data - base.ctypes.data


def build(name, source, axes, want, spacing=None, unit="", channels=(), times=()) -> Volume:
    """Make a Volume from any array-like source.

    ``axes`` has one letter for each axis of ``source``: z, y, x, c (channel), t (time); other letters
    are allowed when their size is 1. ``spacing`` runs x, y, z.
    """
    axes, shape = axes.lower(), tuple(int(n) for n in source.shape)
    if len(axes) != len(shape) or len(set(axes)) != len(axes):
        raise ValueError(f"{name}: the order of its axes is not clear (shape {shape}, axes {axes.upper()})")
    size = dict(zip(axes, shape, strict=True))
    if size.get("c", 1) == 1 and (more := [a for a in ("s", "l") if size.get(a, 1) > 1]):
        axes = axes.replace("c", "_").replace(more[0], "c")  # colours or wavelengths, taken as channels
        channels = ("red", "green", "blue", "alpha")[: size[more[0]]] if more[0] == "s" else ()
    if want.time == "z" and size.get("z", 1) == 1 and size.get("t", 1) > 1:
        axes = axes.replace("z", "_").replace("t", "z")
        if spacing is not None:
            spacing = (*spacing[:2], None)
    size = dict(zip(axes, shape, strict=True))
    if min(shape) < 1:
        raise ValueError(f"{name}: the volume is empty: shape {shape}")
    index: list = [slice(None)] * len(axes)
    for k, a in enumerate(axes):
        if a == "c" or a == "t":
            option, names = ("channel", channels) if a == "c" else ("time", times)
            names = [str(n) for n in names] if len(names) == shape[k] else [""] * shape[k]
            index[k] = want.pick(option, names, name)
        elif a not in "zyx":
            if shape[k] > 1:
                raise ValueError(f"{name} also changes along an axis {a.upper()!r}, which is not supported")
            index[k] = 0
    if size.get("z", 1) == 1 or not {"y", "x"} <= set(axes):
        raise ValueError(
            f"{name} holds a flat image, not a volume. If it is one slice of a stack, give the folder that holds all slices"
        )
    left = [a for a in axes if a in "zyx"]
    order = [left.index(a) for a in "zyx"]
    out_shape = tuple(size[a] for a in "zyx")
    spacing, unit = spacing_and_unit(spacing, unit, name)

    kind = np.dtype(source.dtype)
    if kind.kind not in "biuf":
        raise ValueError(f"{name}: voxels of type {kind} are not supported")
    out_type = np.dtype("u1") if kind.kind == "b" else np.dtype("f4") if kind == np.dtype("f2") else kind
    if out_type.kind == "f" and out_type.itemsize > 8:
        out_type = np.dtype("f8")

    if isinstance(source, np.ndarray):
        a = source[tuple(index)].transpose(order)
        if place := _file_position(a) if kind == out_type else None:
            return mapped(place[0], place[1], kind, out_shape[::-1], spacing, unit, name)
        if not isinstance(source, np.memmap) or a.nbytes <= _IN_MEMORY:
            return Volume(np.ascontiguousarray(a, dtype=out_type), spacing, unit, name)

    # read in slabs along z, so that a large volume never has to be in memory
    where = axes.index("z")
    chunks = getattr(source, "shards", None) or getattr(source, "chunks", None)
    step = chunks[where] if chunks and isinstance(chunks[where], int) else 1
    plane = int(np.prod(out_shape[1:])) * out_type.itemsize
    step = max(step, step * ((1 << 26) // max(1, plane * step)))
    needed = plane * out_shape[0]
    fd = out = None
    if needed > _IN_MEMORY:
        _check_room(tempfile.gettempdir(), needed, name)
        fd, out = temporary_file()
        os.close(fd)
        data = np.memmap(out, dtype=out_type, mode="r+", shape=out_shape)
    else:
        data = np.empty(out_shape, out_type)
    try:
        for z in range(0, out_shape[0], step):
            index[where] = slice(z, min(z + step, out_shape[0]))
            data[z : z + step] = np.asarray(source[tuple(index)]).transpose(order)
        if out is None:
            return Volume(data, spacing, unit, name)
        data.flush()
        del data
        v = mapped(out, 0, out_type, out_shape[::-1], spacing, unit, name)
    except BaseException:
        if out:
            drop(out)
        raise
    keep_with(v, out)
    return v


def needs(module: str, name: str, package: str = "", python: str = ""):
    """Import a reader library, or say how to get it."""
    import importlib
    import sys

    try:
        return importlib.import_module(module)
    except ImportError as e:
        if python and sys.version_info < tuple(int(p) for p in python.split(".")):
            raise ImportError(f"{name}: this file type needs Python {python} or newer") from e
        raise ImportError(
            f"{name}: this file type needs one more package: pip install {package or module}"
        ) from e
