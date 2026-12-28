"""Copies of a volume at several sizes, cut into bricks, so that a browser can show any size of volume.

Level 0 is the volume itself and is never copied. Each further level has about half the resolution, except
along axes whose voxels are already coarse. A brick is 64 voxels wide plus one voxel of its neighbours on
each side, and every brick is 8 bits deep.
"""

from __future__ import annotations

import os
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

BRICK = 64
_SLAB = 16  # slices worked on at once; a multiple of 2
_IN_MEMORY = 1 << 28


def look(data) -> dict:
    """What a sample of the voxels says: the brightness range to show, and whether this is a vessel map."""
    z = np.unique(np.linspace(0, data.shape[0] - 1, 24).astype(int))
    step = max(1, int(max(data.shape[1:]) / 512))
    v = np.stack([np.asarray(data[k, ::step, ::step]) for k in z]).ravel()
    if v.dtype.kind == "f":
        v = v[np.isfinite(v)]
    if not v.size:
        v = np.zeros(1)
    values = np.unique(v)
    whole = v.dtype.kind in "bui" or bool((values == np.round(values)).all())
    # a map has one value, or a few labels, on an empty ground
    is_map = len(values) <= 2 or (whole and len(values) <= 64 and float((v == 0).mean()) > 0.6)
    lo, hi = (float(q) for q in np.percentile(v.astype("f8"), [0.5, 99.9]))
    if not hi > lo:
        lo, hi = float(values[0]), float(values[-1])
    if not hi > lo:
        hi = lo + 1
    return dict(low=lo, high=hi, is_map=is_map)


class Pyramid:
    """``data`` has axes z, y, x and ``spacing`` runs x, y, z.

    With ``threshold`` the volume is shown as a map: voxels above it are white and the others black.
    """

    def __init__(self, data, spacing, *, low=0.0, high=1.0, threshold=None, folder=None, progress=None):
        self.data, self.low, self.high, self.threshold = data, float(low), float(high), threshold
        self.dims, self.factors = [tuple(data.shape)], [(1, 1, 1)]
        side = np.array(spacing[::-1], float)
        while max(self.dims[-1]) > BRICK:
            d, f = np.array(self.dims[-1]), np.array(self.factors[-1])
            now = side * f
            halve = (d > 1) & (now < 2 * now[d > BRICK].min())
            self.dims.append(tuple(int(n) for n in np.where(halve, (d + 1) // 2, d)))
            self.factors.append(tuple(int(n) for n in np.where(halve, f * 2, f)))
        self.grids = [tuple(-(-n // BRICK) for n in d) for d in self.dims]
        self.maxima = [np.zeros(g, "u1") for g in self.grids]
        self.levels: list = [None]
        total, done = sum(d[0] for d in self.dims), 0
        with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
            for level, d in enumerate(self.dims):
                last = level == len(self.dims) - 1
                out = None if last else self._room(self.dims[level + 1], folder)
                parts = [None] * -(-d[0] // _SLAB)

                def work(k, level=level, d=d, out=out, parts=parts):
                    a = self._read(
                        level, (slice(k * _SLAB, min(d[0], (k + 1) * _SLAB)), slice(None), slice(None))
                    )
                    parts[k] = _brick_max(a)
                    if out is not None:
                        f = [b // a for a, b in zip(self.factors[level], self.factors[level + 1])]
                        z = k * _SLAB // f[0]
                        small = _shrink(a, f)
                        out[z : z + len(small)] = small

                jobs = [pool.submit(work, k) for k in range(len(parts))]
                try:
                    for k, job in enumerate(jobs):
                        job.result()
                        if progress:
                            progress("Preparing the view", done + min(d[0], (k + 1) * _SLAB), total)
                except BaseException:
                    for job in jobs:
                        job.cancel()
                    raise
                for k, part in enumerate(parts):
                    b = k * _SLAB // BRICK
                    np.maximum(self.maxima[level][b], part, out=self.maxima[level][b])
                done += d[0]
                if out is not None:
                    self.levels.append(out)

    @staticmethod
    def _room(shape, folder):
        if np.prod(shape, dtype=np.int64) <= _IN_MEMORY:
            return np.empty(shape, "u1")
        fd, path = tempfile.mkstemp(suffix=".level", dir=folder)
        os.close(fd)
        return np.memmap(path, "u1", "w+", shape=shape)

    def _read(self, level, where):
        return np.asarray(self.levels[level][where]) if level else self.to_bytes(self.data[where])

    def to_bytes(self, a) -> np.ndarray:
        """Voxels as 0 to 255."""
        a = np.asarray(a)
        if self.threshold is not None:
            return (a > self.threshold).astype("u1") * np.uint8(255)
        if a.dtype == np.uint8 and self.low == 0 and self.high == 255:
            return a
        v = np.rint((a.astype("f4") - self.low) * (255 / (self.high - self.low)))
        return np.clip(np.nan_to_num(v, nan=0.0, posinf=255, neginf=0), 0, 255).astype("u1")

    def update(self, box):
        """Bring the smaller copies up to date after the voxels in ``box``, three slices, were changed."""
        low, high = np.array([b.start for b in box]), np.array([b.stop for b in box])
        for level, d in enumerate(self.dims):
            if level:
                f = [b // a for a, b in zip(self.factors[level - 1], self.factors[level])]
                low, high = low // f, np.minimum(-(-high // f), d)
                fine = tuple(
                    slice(int(a * k), int(min(b * k, n)))
                    for a, b, k, n in zip(low, high, f, self.dims[level - 1])
                )
                self.levels[level][tuple(map(slice, low, high))] = _shrink(self._read(level - 1, fine), f)
            for at in np.ndindex(*(-(-high // BRICK) - low // BRICK)):
                k = tuple(low // BRICK + at)
                whole = tuple(slice(int(b) * BRICK, min(n, (int(b) + 1) * BRICK)) for b, n in zip(k, d))
                self.maxima[level][k] = self._read(level, whole).max()

    def brick(self, level, x, y, z) -> bytes:
        dims, grid = self.dims[level], self.grids[level]
        at = (z, y, x)
        if not all(0 <= b < g for b, g in zip(at, grid)):
            raise IndexError("no such brick")
        rows = [np.clip(np.arange(b * BRICK - 1, (b + 1) * BRICK + 1), 0, n - 1) for b, n in zip(at, dims)]
        a = self._read(level, tuple(slice(r[0], r[-1] + 1) for r in rows))
        if a.shape != (BRICK + 2,) * 3:
            a = a[np.ix_(*[r - r[0] for r in rows])]
        return a.tobytes()

    def slice(self, axis: str, index: int, most: int = 2048):
        """One plane as bytes, with its height, width and the step between the voxels that were kept."""
        k = "zyx".index(axis)
        where: list = [slice(None)] * 3
        where[k] = min(max(int(index), 0), self.dims[0][k] - 1)
        step = -(-max(n for i, n in enumerate(self.dims[0]) if i != k) // most)
        a = self.to_bytes(np.asarray(self.data[tuple(where)])[::step, ::step])
        return a, step

    def describe(self) -> dict:
        """Everything runs x, y, z here."""
        return dict(
            dims=[d[::-1] for d in self.dims],
            factors=[f[::-1] for f in self.factors],
            grids=[g[::-1] for g in self.grids],
            maxima=[m.ravel().tolist() for m in self.maxima],
            low=self.low,
            high=self.high,
            is_map=self.threshold is not None,
        )


def _brick_max(a):
    y, x = a.shape[1:]
    flat = a.max(0)
    flat = np.maximum.reduceat(flat, np.arange(0, y, BRICK), axis=0)
    return np.maximum.reduceat(flat, np.arange(0, x, BRICK), axis=1)


def _shrink(a, f):
    """Mean over f[0] x f[1] x f[2] voxels, where each is 1 or 2."""
    odd = [(0, -n % k) for n, k in zip(a.shape, f)]
    if any(p for _, p in odd):
        a = np.pad(a, odd, mode="edge")
    s = a.astype("u2")
    if f[0] == 2:
        s = s[::2] + s[1::2]
    if f[1] == 2:
        s = s[:, ::2] + s[:, 1::2]
    if f[2] == 2:
        s = s[:, :, ::2] + s[:, :, 1::2]
    n = f[0] * f[1] * f[2]
    return ((s + n // 2) // n).astype("u1")
