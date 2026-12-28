"""From a vessel map to a graph."""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ._engine import core
from .graph import VesselGraph
from .io import _TYPES, Volume, _unit, check_spacing, read_volume
from .masking import read_mask


@dataclass(frozen=True)
class Settings:
    """Settings of the contraction. The defaults fit most volumes; lengths count working voxels."""

    speed: float = 0.05  #: how strongly a node is held in place in each step
    distance: float = 0.5  #: weight of the neighbours by distance
    medial: float = 0.5  #: weight of the neighbours by radius, which pulls towards the vessel middle
    angle: float = 10.0  #: a node is on the centreline when its links are this straight, in degrees
    stop: float = 0.002  #: contraction ends when the area of small loops, per vessel voxel, is below this
    free_steps: int = 3  #: steps taken before the stop rule is checked
    polygon_area: float = 50.0  #: loops with a smaller area than this are closed
    polygon_size: int = 10  #: loops with fewer nodes than this may be closed

    def _values(self):
        a = (self.speed, self.distance, self.medial, self.angle, self.stop)
        if not all(math.isfinite(v) and v >= 0 for v in (*a, self.polygon_area)) or self.speed == 0:
            raise ValueError("settings must be zero or more, and speed must be above zero")
        if self.free_steps < 1 or self.polygon_size < 3:
            raise ValueError("free_steps must be at least 1 and polygon_size at least 3")
        return tuple(map(float, a)), int(self.free_steps), float(self.polygon_area), int(self.polygon_size)


def extract(
    volume,
    *,
    mask=None,
    mask_grow: float = 0,
    spacing=None,
    unit: str | None = None,
    threshold: float = 0,
    grid: float | None = None,
    accuracy: bool = True,
    block: int = 100,
    margin: int = 16,
    threads: int | None = None,
    settings: Settings | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> VesselGraph:
    """Build the graph of a segmented vessel volume.

    Parameters
    ----------
    volume
        A file path, a :class:`Volume`, or a 3D NumPy array with axes z, y, x (slices first).
        For an array with axes x, y, z, such as nibabel returns, pass ``array.transpose()``.
    spacing
        Voxel size along x, y, z. Replaces the spacing in the file. Without either, voxels are cubes of side 1.
    unit
        Name of the length unit, for the output.
    mask, mask_grow
        Keep only what is inside this mask, as in :func:`segment`. Not needed when ``segment`` had the mask already.
    threshold
        Voxels above this value are vessel.
    grid
        Side of the cubic working voxels, in the unit of the spacing. Default: the finest spacing.
    accuracy
        Measure radii on the vessel section, recover lost branches, remove false ones and place branch points.
    block, margin
        Size of the blocks that are held in memory, and the overlap around them, in working voxels.
        Smaller blocks need less memory. The margin should be at least the largest vessel radius.
    threads
        Processor threads. Default: all of them.
    progress
        Called as ``progress(stage, done, total)``. An error raised in it stops the run.
    """
    if isinstance(volume, (str, os.PathLike)):
        volume = read_volume(volume)
    elif not isinstance(volume, Volume):
        volume = Volume(np.asarray(volume))
    if spacing is not None:
        spacing = check_spacing(spacing)
        unit = unit or (volume.unit if volume.spacing else "unit")
    elif volume.spacing:
        spacing, unit = volume.spacing, unit or volume.unit
    else:
        spacing, unit = (1.0, 1.0, 1.0), unit or "voxel"
        if volume.name != "array":
            warnings.warn(
                f"{volume.name} gives no voxel spacing, so cubic voxels of side 1 are assumed. Pass spacing=(x, y, z) to set it.",
                stacklevel=2,
            )
    if grid is not None and not (math.isfinite(grid) and grid > 0):
        raise ValueError(f"grid must be positive; got {grid}")
    if not math.isfinite(threshold):
        raise ValueError("threshold must be a finite number")
    if int(block) < 16 or int(margin) < 4:
        raise ValueError("block must be at least 16 and margin at least 4")
    threads = core.max_threads() if threads is None else int(threads)
    if threads < 1:
        raise ValueError("threads must be at least 1")
    contraction, free_steps, area, size = (settings or Settings())._values()

    data, offset = volume.data, 0
    if mask is not None:
        if data.dtype.kind not in "buif":
            raise TypeError(f"voxels of type {data.dtype} are not supported")
        data = (data > threshold) & read_mask(mask, volume, grow=mask_grow, spacing=spacing)
        threshold = 0
    dtype = data.dtype
    if dtype.kind == "b":
        dtype = np.dtype("u1")
    elif f"{dtype.kind}{dtype.itemsize}" not in _TYPES:
        if dtype.kind in "iu":
            data = data > threshold
            dtype, threshold = np.dtype("u1"), 0
        elif dtype.kind == "f":
            data = data.astype("f4")
            dtype = data.dtype
        else:
            raise TypeError(f"voxels of type {dtype} are not supported")
    if volume._file and mask is None:
        source, offset = volume._file
    else:
        source = np.ascontiguousarray(data).reshape(-1).view(np.uint8)
        source.flags.writeable = False
    out = core.extract(
        source, offset, f"{dtype.kind}{dtype.itemsize}", not dtype.isnative, data.shape, spacing[::-1], float(threshold),
        float(grid or 0), int(block), int(margin), threads, bool(accuracy), contraction, free_steps, area, size, progress,
    )  # fmt: skip
    info = {k: v for k, v in out.items() if k not in ("positions", "radii", "edges")}
    info.update(source=volume.name, spacing=spacing, threads=threads)
    return VesselGraph(out["positions"], out["radii"], out["edges"], unit=_unit(unit), info=info)
