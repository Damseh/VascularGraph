"""Opening volume files of any supported type.

Every reader returns a :class:`Volume`. Uncompressed files are not loaded: they are mapped, and the
extraction reads them block by block. To add a format, write a function that takes a path and a ``Want``
(the chosen channel, time point, image and level) and returns a Volume, and list its endings in ``_READERS``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .readers import arrays, dicom, folders, headers, microscopes, tiff
from .readers.base import _TYPES, ChoiceNeeded, Volume, Want, check_spacing, mapped
from .readers.base import unit_name as _unit

__all__ = ["_TYPES", "ChoiceNeeded", "Volume", "_unit", "check_spacing", "read_volume", "supported_formats"]


def supported_formats() -> list[str]:
    """File endings that :func:`read_volume` accepts. It also accepts folders of slices, DICOM and OME-Zarr."""
    return sorted(_READERS)


def read_volume(path, shape=None, dtype="uint8", *, channel=None, time=None, image=None, level=0) -> Volume:
    """Open a volume and read its voxel spacing.

    Parameters
    ----------
    path
        A file, a ZIP file, or a folder that holds DICOM files, an OME-Zarr volume or one image per slice.
    shape, dtype
        Size as x, y, z and voxel type of a ``.raw`` file, which carries no header.
    channel, time, image
        Which one to read, as a number from 0 or a name, when the file holds several. Without a choice,
        :class:`ChoiceNeeded` is raised and lists them. ``time="z"`` reads a time series as a stack of slices.
    level
        0 is the full size. OME-Zarr and Imaris files also hold smaller copies: 1, 2 and so on.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no such file: {path}")
    name = path.name.lower()
    if path.is_file() and name.endswith(".raw"):
        return _raw(path, shape, dtype)
    want = Want(channel, time, image, int(level))
    if want.level < 0:
        raise ValueError("level must be 0 or more")
    volume = _open(path, want)
    want.finish(path.name)
    return volume


def _open(path: Path, want: Want) -> Volume:
    """Find the reader by the ending, or by the content when the ending says nothing."""
    name = path.name.lower()
    if path.is_dir():
        reader, ending = folders.folder, "volume folder"
    else:
        ending = next((e for e in sorted(_READERS, key=len, reverse=True) if name.endswith(e)), None)
        reader = _READERS.get(ending)
        if reader is None and dicom.is_dicom(path):
            reader, ending = dicom.dicom, "DICOM"
        if reader is None:
            raise ValueError(
                f"unknown file type: {path.name}. Supported: {', '.join([*supported_formats(), '.raw'])}"
            )
    try:
        return reader(path, want)
    except (ValueError, ImportError, FileNotFoundError, MemoryError):
        raise
    except OSError as e:
        if e.errno:  # a real problem of the disk, not of the content
            raise
        raise ValueError(f"{path.name} is damaged or is not a {ending} file ({e})") from e
    except Exception as e:  # the reader libraries raise many kinds of errors on damaged files
        raise ValueError(f"{path.name} is damaged or is not a {ending} file ({e or type(e).__name__})") from e


def _raw(path, shape, dtype) -> Volume:
    if shape is None:
        raise ValueError("a .raw file has no header: give its size as shape=(x, y, z)")
    x, y, z = (int(s) for s in shape)
    if min(x, y, z) < 1:
        raise ValueError(f"the size must be positive; got {(x, y, z)}")
    dtype = np.dtype(dtype)
    needed = math.prod((x, y, z)) * dtype.itemsize
    if path.stat().st_size != needed:
        raise ValueError(
            f"{path.name} has {path.stat().st_size} bytes, but {x} x {y} x {z} {dtype} voxels need {needed}"
        )
    return mapped(path, 0, dtype, (x, y, z), None, "", path.name)


_READERS: dict[str, Callable[[Path, Want], Volume]] = {
    ".nii": headers.nifti,
    ".nii.gz": headers.nifti,
    ".hdr": headers.nifti,
    ".img": headers.nifti,
    ".img.gz": headers.nifti,
    ".mgh": headers.freesurfer,
    ".mgz": headers.freesurfer,
    ".nrrd": headers.nrrd,
    ".nhdr": headers.nrrd,
    ".mha": headers.metaimage,
    ".mhd": headers.metaimage,
    ".isq": headers.scanco,
    ".am": headers.amira,
    ".vti": headers.vtk_xml,
    ".vtk": headers.vtk_legacy,
    ".tif": tiff.tiff,
    ".tiff": tiff.tiff,
    ".btf": tiff.tiff,
    ".lsm": tiff.tiff,
    ".dcm": dicom.dicom,
    ".ima": dicom.dicom,
    ".zarr.zip": arrays.zarr_zip,
    ".ozx": arrays.zarr_zip,
    ".ims": arrays.imaris,
    ".h5": arrays.hdf5,
    ".hdf5": arrays.hdf5,
    ".mat": arrays.matlab,
    ".npy": arrays.numpy_file,
    ".npz": arrays.numpy_file,
    ".mnc": arrays.minc,
    ".czi": microscopes.zeiss,
    ".nd2": microscopes.nikon,
    ".lif": microscopes.leica,
    ".oir": microscopes.olympus_oir,
    ".oib": microscopes.olympus_oib,
    ".oif": microscopes.olympus_oib,
    ".zip": folders.zipped,
}
