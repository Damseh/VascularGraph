"""Keeping only what is inside a mask, such as the brain without the skull and scalp around it."""

from __future__ import annotations

import math
import os
import warnings
from itertools import product

import numpy as np

from .io import Volume, check_spacing, read_volume


def read_mask(mask, volume: Volume, *, grow: float = 0, spacing=None) -> np.ndarray:
    """The part of ``volume`` that a mask keeps, as an array of true and false with the axes z, y, x.

    Parameters
    ----------
    mask
        A path, a :class:`Volume` or an array with the same voxels as ``volume``. Values above 0 are inside, so
        a mask, a map with labels and a scan whose skull was already removed all work.
    grow
        Move the border of the mask outwards by this distance, in the unit of the spacing. Vessels on the
        surface of the brain and at its base lie at the very border of a tight mask.
    spacing
        As in :func:`extract`. Only ``grow`` uses it.
    """
    grow = float(grow)
    if not (math.isfinite(grow) and grow >= 0):
        raise ValueError(f"the mask can grow by 0 or more; got {grow}")
    shape = volume.data.shape
    if isinstance(mask, (str, os.PathLike)):
        # a .raw file has no header; as a mask it must have the size of the volume
        raw = os.fspath(mask).lower().endswith(".raw")
        mask = read_volume(mask, shape=shape[::-1] if raw else None)
    elif not isinstance(mask, Volume):
        mask = Volume(np.asarray(mask))
    if mask.data.dtype.kind not in "buif":
        raise TypeError(f"a mask with voxels of type {mask.data.dtype} is not supported")
    if mask.data.shape != shape:
        size = lambda s: " x ".join(map(str, s[::-1]))
        raise ValueError(
            f"the mask has {size(mask.data.shape)} voxels and the volume has {size(shape)}. "
            "A mask must have the same voxels as the volume it belongs to: make it from this volume, "
            "or resample it to this volume first"
        )
    _same_place(mask, volume)
    inside = mask.data > 0
    if not inside.any():
        raise ValueError("the mask is empty: it has no value above 0")
    if grow:
        inside = _grown(inside, grow, check_spacing(spacing or volume.spacing or (1, 1, 1))[::-1])
    if inside.all():
        warnings.warn("the mask covers the whole volume, so it removes nothing", stacklevel=2)
    return inside


def apply_mask(volume, mask, *, grow: float = 0) -> Volume:
    """A copy of a volume in which everything outside a mask has the lowest value, for viewing and saving.

    To find vessels, give the mask to :func:`segment` instead: the border that is cut here can look like a vessel.
    ``mask`` and ``grow`` are described at :func:`read_mask`.
    """
    if isinstance(volume, (str, os.PathLike)):
        volume = read_volume(volume)
    elif not isinstance(volume, Volume):
        volume = Volume(np.asarray(volume))
    return cut(volume, read_mask(mask, volume, grow=grow))


def cut(volume: Volume, inside: np.ndarray) -> Volume:
    data = volume.data
    low = np.nan_to_num(np.nanmin(data))
    out = np.where(inside, data, low).astype(data.dtype, copy=False)
    return Volume(out, volume.spacing, volume.unit, volume.name, _place=volume._place)


def box(inside: np.ndarray) -> tuple[slice, slice, slice]:
    """The smallest box that holds the inside of a mask."""
    out = []
    for axis in range(3):
        found = np.flatnonzero(inside.any(tuple(a for a in range(3) if a != axis)))
        out.append(slice(int(found[0]), int(found[-1]) + 1))
    return tuple(out)


def _grown(inside, distance, size):
    from scipy import ndimage

    around = tuple(
        slice(max(0, b.start - math.ceil(distance / s)), b.stop + math.ceil(distance / s))
        for b, s in zip(box(inside), size)
    )
    out = inside.copy()
    out[around] = ndimage.distance_transform_edt(~inside[around], sampling=size) <= distance
    return out


def _same_place(mask, volume):
    """Warn when the files say that the mask lies elsewhere, for example mirrored. The voxels alone cannot tell."""
    a, b = mask._place, volume._place
    if a is not None and b is not None:
        z, y, x = volume.data.shape
        corners = np.array(list(product((0, x - 1), (0, y - 1), (0, z - 1), (1,)))).T
        apart = np.linalg.norm(((a - b) @ corners)[:3], axis=0).max()
        wrong = apart > 1.5 * np.linalg.norm(b[:3, :3], axis=0).max()
    elif mask.spacing and volume.spacing and mask.unit == volume.unit:
        wrong = not np.allclose(mask.spacing, volume.spacing, rtol=0.01)
    else:
        wrong = False
    if wrong:
        warnings.warn(
            f"{mask.name} and {volume.name} state different places or directions in the body, so the mask may be shifted "
            "or mirrored. Check it on the slices",
            stacklevel=3,
        )
