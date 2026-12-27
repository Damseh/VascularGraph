"""Small vessel maps with a known answer, for trying the package and for its tests."""

from __future__ import annotations

import numpy as np

from .graph import VesselGraph


def synthetic_vessels(size: int = 96, spacing=(1.0, 1.0, 1.0)) -> tuple[np.ndarray, VesselGraph]:
    """A small vessel tree with four junctions, one loop and radii from 3 to 6.

    Returns the vessel map (axes z, y, x) and the true graph. ``size`` is the side of the cube in units of length;
    ``spacing`` is the voxel size along x, y, z.
    """
    k = size / 96
    points = np.array(
        [[10, 48, 20], [36, 48, 28], [62, 50, 36], [86, 54, 44], [40, 20, 60], [66, 22, 66], [60, 80, 60], [40, 12, 82], [88, 16, 80]], float
    )  # fmt: skip
    links = [(0, 1), (1, 2), (2, 3), (1, 4), (4, 5), (5, 2), (2, 6), (4, 7), (5, 8)]
    width = [6, 5.5, 5, 3.5, 3, 3.5, 4, 3, 3]
    points, width = points * k, np.array(width) * k
    spacing = np.asarray(spacing, float)
    n = np.maximum(1, np.round(size / spacing).astype(int))
    x, y, z = np.meshgrid(*(np.arange(m) * s for m, s in zip(n, spacing)), indexing="ij")
    grid = np.stack([x, y, z], -1)
    vessel = np.zeros(grid.shape[:3], bool)
    positions, radii, edges = list(points), [0.0] * len(points), []
    for (a, b), r in zip(links, width):
        d = points[b] - points[a]
        length = np.linalg.norm(d)
        t = np.clip(((grid - points[a]) @ d) / length**2, 0, 1)
        vessel |= np.linalg.norm(grid - points[a] - t[..., None] * d, axis=-1) <= r
        m = max(2, int(length))
        last = a
        for i in range(1, m):
            positions.append(points[a] + d * i / m)
            radii.append(r)
            edges.append((last, len(positions) - 1))
            last = len(positions) - 1
        edges.append((last, b))
        for e in (a, b):
            radii[e] = max(radii[e], r)
    return vessel.transpose(2, 1, 0), VesselGraph(
        np.array(positions), np.array(radii), np.array(edges), "unit"
    )
