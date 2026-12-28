"""Smooth vessel walls around a graph, for display and for 3D files. The graph itself is not changed."""

from __future__ import annotations

import json
import os
import struct
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ._engine import core
from .graph import VesselGraph

RAMP = np.array(
    [[91, 98, 214], [55, 149, 201], [47, 183, 154], [147, 213, 88], [253, 227, 58]], float
)  # the colours of the browser interface, from thin to thick


def voxel_side(graph: VesselGraph) -> float:
    """The length that counts as one voxel. Without a known one, thin vessels are 1.5 voxels in radius."""
    if graph.voxel:
        return graph.voxel
    r = float(np.percentile(graph.radii, 10)) if graph.n_nodes else 1.0
    return r / 1.5 if r > 0 else 1.0


def make(graph: VesselGraph, vessel, side: float, smooth: float = 1.0, fillet: float = 0.8):
    """The C++ object with the smooth lines, in voxels of this side."""
    if not (0 <= smooth <= 10 and 0 <= fillet <= 3):
        raise ValueError("smooth must be between 0 and 10, and fillet between 0 and 3")
    if not (
        np.isfinite(graph.positions).all() and np.isfinite(graph.radii).all() and (graph.radii >= 0).all()
    ):
        raise ValueError("a position or a radius is not a usable number")
    return core.Surface.make(
        np.ascontiguousarray(graph.positions / side), np.ascontiguousarray(graph.radii / side),
        np.ascontiguousarray(graph.edges), np.ascontiguousarray(vessel, np.uint32), smooth, fillet,
    )  # fmt: skip


def lines(graph: VesselGraph, amount: float) -> VesselGraph:
    if amount == 0:
        return VesselGraph(
            graph.positions.copy(), graph.radii.copy(), graph.edges, graph.unit, dict(graph.info)
        )
    side = voxel_side(graph)
    out = make(graph, np.zeros(graph.n_edges), side, amount).lines()
    info = {**graph.info, "smooth": float(amount)}
    return VesselGraph(
        out["node_points"] * float(side), out["node_radii"] * float(side), graph.edges, graph.unit, info
    )


def build(graph: VesselGraph, smooth: float, fillet: float, detail: float) -> SurfaceMesh:
    if not 0.2 <= detail <= 2:
        raise ValueError("detail must be between 0.2 and 2")
    from .web.measure import vessels

    side = voxel_side(graph)
    shape = make(graph, vessels(graph)["link"], side, smooth, fillet)
    tiles, _ = shape.tiles(1)
    with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
        found = list(pool.map(lambda c: shape.mesh(c, [v + 1 for v in c], detail), tiles.tolist()))
        points, triangles = _join(found)
        # even out the triangles along the borders between the tiles, in tiles that lie across them
        for shift in (1 / 2, 1 / 4):
            points, triangles = _improve(shape, points, triangles, detail, shift, pool)
    m = shape.finish(points, triangles)
    # a few triangles can pass through each other in narrow gaps: draw those places finer
    for attempt in range(6):
        crossing = core.crossings(m["points"], m["triangles"])
        if not len(crossing):
            break
        points, triangles = _redraw(shape, m["points"], m["triangles"], crossing, detail, attempt)
        m = shape.describe(points, triangles)
    else:
        left = len(core.crossings(m["points"], m["triangles"]))
        if left:
            warnings.warn(f"{left} triangles of the surface pass through each other", stacklevel=3)
    normals = m["normals"][:, :3].astype("f4")
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-9
    return SurfaceMesh(
        (m["points"] * side).astype("f4"), normals, m["triangles"].astype("u4"),
        (m["radii"] * side).astype("f4"), m["vessel"], graph.unit,
    )  # fmt: skip


def _join(found):
    """One mesh from the tiles. Neighbours have the points on their common border at exactly the same place."""
    if not found:
        return np.zeros((0, 3), "f4"), np.zeros((0, 3), "i4")
    points = np.concatenate([m["points"] for m in found])
    border = np.flatnonzero(np.concatenate([m["border"] for m in found]))
    shift = np.cumsum([0, *(len(m["points"]) for m in found[:-1])])
    triangles = np.concatenate([m["triangles"] + np.int32(s) for m, s in zip(found, shift.tolist())])
    number = np.arange(len(points))
    if len(border):
        place = (points[border] + 0.0).view("V12").reshape(-1)
        _, first, same = np.unique(place, return_index=True, return_inverse=True)
        number[border] = border[first][same.reshape(-1)]
    return _used(points, number[triangles])


def _used(points, triangles):
    keep = np.zeros(len(points), bool)
    keep[triangles.reshape(-1)] = True
    return points[keep], (np.cumsum(keep, dtype="i4") - 1).astype("i4")[triangles]


def _improve(shape, points, triangles, detail, shift, pool):
    if not len(triangles):
        return points, triangles
    middle = points[triangles].mean(1)
    tile = np.floor(middle / core.SURFACE_CELL + shift).astype(np.int64)
    _, tile = np.unique(tile, axis=0, return_inverse=True)
    order = np.argsort(tile.reshape(-1), kind="stable")
    cuts = np.flatnonzero(np.diff(tile.reshape(-1)[order])) + 1

    def work(own):
        old, new = np.unique(triangles[own], return_inverse=True)
        p, t, was = shape.improve(points[old], new.reshape(-1, 3).astype("i4"), detail, 2)
        return p, t, np.where(was >= 0, old[was], -1)

    done = list(pool.map(work, np.split(order, cuts)))
    shifts = np.cumsum([len(points), *(len(p) for p, _, _ in done[:-1])]).tolist()
    everything = np.concatenate([points, *(p for p, _, _ in done)])
    out = [np.where(was >= 0, was, np.arange(len(p)) + s)[t] for (p, t, was), s in zip(done, shifts)]
    return _used(everything, np.concatenate(out))


def _redraw(shape, points, triangles, where, detail, attempt):
    """New, smaller triangles around the given ones."""
    near = np.zeros(len(points), bool)
    near[triangles[where]] = True
    for _ in range(3 + attempt):
        own = near[triangles].any(1)
        near[triangles[own]] = True
    old, new = np.unique(triangles[own], return_inverse=True)
    p, t, was = shape.improve(
        points[old], new.reshape(-1, 3).astype("i4"), detail * (0.5 if attempt % 2 else 0.7), 3
    )
    number = np.where(was >= 0, old[was], np.arange(len(p)) + len(points))
    return _used(np.concatenate([points, p]), np.concatenate([triangles[~own], number[t].astype("i4")]))


@dataclass(eq=False)
class SurfaceMesh:
    """A closed triangle mesh that does not cross itself, see :meth:`check`.

    Every point has a normal, the vessel radius and the number of its vessel.
    """

    points: np.ndarray
    normals: np.ndarray
    triangles: np.ndarray
    radii: np.ndarray
    vessel: np.ndarray
    unit: str = "voxel"

    @property
    def volume(self) -> float:
        a, b, c = (self.points[self.triangles[:, k]].astype(float) for k in range(3))
        return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6)

    @property
    def area(self) -> float:
        a, b, c = (self.points[self.triangles[:, k]].astype(float) for k in range(3))
        return float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2)

    def check(self) -> dict:
        """Whether a simulation or a 3D printer can use the mesh.

        ``ok`` is True when all of these are 0: ``open_edges``, edges that do not have exactly two triangles, with
        opposite directions; ``crossings``, triangles that pass through each other; and ``empty``, triangles without area.
        ``parts`` and ``loops`` count the separate pieces of the surface and the loops that the vessels form. They can differ
        a little from those of the graph, for example because a loop smaller than the vessels around it closes up.
        """
        t, n = self.triangles.astype(np.int64), len(self.points)
        if not len(t):
            return dict(ok=True, open_edges=0, crossings=0, empty=0, parts=0, loops=0)
        a = np.concatenate([t[:, 0], t[:, 1], t[:, 2]])
        b = np.concatenate([t[:, 1], t[:, 2], t[:, 0]])
        there, back = np.sort(a * n + b), np.sort(b * n + a)
        edges, uses = np.unique(np.minimum(a, b) * n + np.maximum(a, b), return_counts=True)
        paired = np.array_equal(there, back)
        wrong = int((uses != 2).sum()) or (0 if paired else int((there != back).sum()))
        p = self.points[t].astype(float)
        area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
        links = coo_matrix((np.ones(len(a), "i1"), (a, b)), shape=(n, n))
        used = np.unique(t)
        parts = len(np.unique(connected_components(links, directed=False)[1][used]))
        crossings = len(core.crossings(self.points.astype("f4"), self.triangles.astype("i4")))
        empty = int((area == 0).sum())
        loops = parts - (len(used) - len(edges) + len(t)) // 2
        return dict(
            ok=not (wrong or crossings or empty), open_edges=wrong, crossings=crossings, empty=empty, parts=parts, loops=loops,
        )  # fmt: skip

    def colours(self) -> np.ndarray:
        """Red, green and blue of each point, by radius."""
        if not len(self.radii):
            return np.zeros((0, 3), "u1")
        low, high = np.percentile(self.radii, [2, 98])
        t = np.clip((self.radii - low) / max(high - low, 1e-9), 0, 1) * 4
        return np.stack([np.interp(t, range(5), RAMP[:, k]) for k in range(3)], 1).round().astype("u1")

    def __repr__(self):
        return f"SurfaceMesh({len(self.points)} points, {len(self.triangles)} triangles, unit {self.unit})"

    def save(self, path) -> Path:
        """Write the mesh. The ending sets the format.

        ``.glb``  with colours, for PowerPoint, Blender and web pages
        ``.ply``  with colours, radius and vessel number, for ParaView, MeshLab and Python
        ``.stl``  the shape alone, for 3D printing and simulation
        """
        path = Path(path)
        kind = path.suffix.lower()
        if kind not in (".glb", ".ply", ".stl"):
            raise ValueError(f"cannot write {path.name}: use .glb, .ply or .stl")
        path.write_bytes({".glb": self._glb, ".ply": self._ply, ".stl": self._stl}[kind]())
        return path

    def _stl(self) -> bytes:
        rows = np.zeros(len(self.triangles), [("n", "<f4", 3), ("p", "<f4", (3, 3)), ("x", "<u2")])
        rows["p"] = self.points[self.triangles]
        n = np.cross(rows["p"][:, 1] - rows["p"][:, 0], rows["p"][:, 2] - rows["p"][:, 0])
        rows["n"] = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-20)
        head = f"vascgraph surface, unit {self.unit}".encode("ascii", "replace")[:80].ljust(80)
        return head + struct.pack("<I", len(rows)) + rows.tobytes()

    def _ply(self) -> bytes:
        names = [*"xyz", "nx", "ny", "nz", "radius"]
        kinds = [(k, "<f4") for k in names] + [
            ("vessel", "<i4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ]
        rows = np.empty(len(self.points), kinds)
        for k, v in zip(names, [*self.points.T, *self.normals.T, self.radii]):
            rows[k] = v
        rows["vessel"] = self.vessel
        for k, v in zip(("red", "green", "blue"), self.colours().T):
            rows[k] = v
        faces = np.empty(len(self.triangles), [("n", "u1"), ("i", "<i4", 3)])
        faces["n"], faces["i"] = 3, self.triangles
        types = {"<f4": "float", "<i4": "int", "u1": "uchar"}
        unit = self.unit.encode("ascii", "replace").decode().replace("\n", " ")
        head = ["ply", "format binary_little_endian 1.0", f"comment lengths in {unit}", f"element vertex {len(rows)}",
                *(f"property {types[t]} {k}" for k, t in kinds), f"element face {len(faces)}",
                "property list uchar int vertex_indices", "end_header"]  # fmt: skip
        return ("\n".join(head) + "\n").encode() + rows.tobytes() + faces.tobytes()

    def _glb(self) -> bytes:
        points = (
            self.points - (self.points.min(0) + self.points.max(0)) / 2 if len(self.points) else self.points
        )
        colours = np.full((len(points), 4), 255, "u1")
        # the format wants linear light
        colours[:, :3] = np.round(255 * (self.colours() / 255.0) ** 2.2)
        parts = [
            points.astype("<f4"),
            self.normals.astype("<f4"),
            colours,
            self.triangles.astype("<u4").ravel(),
        ]
        views, body = [], b""
        for part, target in zip(parts, (34962, 34962, 34962, 34963)):
            views.append(dict(buffer=0, byteOffset=len(body), byteLength=part.nbytes, target=target))
            body += part.tobytes()
        n = len(points)
        box = dict(min=points.min(0).tolist(), max=points.max(0).tolist()) if n else {}
        about = dict(
            asset=dict(version="2.0", generator="vascgraph"), scene=0, scenes=[dict(nodes=[0])],
            nodes=[dict(mesh=0, name="vessels")],
            materials=[dict(pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=0.55))],
            meshes=[dict(primitives=[dict(attributes=dict(POSITION=0, NORMAL=1, COLOR_0=2), indices=3, material=0)])],
            accessors=[
                dict(bufferView=0, componentType=5126, count=n, type="VEC3", **box),
                dict(bufferView=1, componentType=5126, count=n, type="VEC3"),
                dict(bufferView=2, componentType=5121, count=n, type="VEC4", normalized=True),
                dict(bufferView=3, componentType=5125, count=parts[3].size, type="SCALAR"),
            ],
            bufferViews=views, buffers=[dict(byteLength=len(body))],
        )  # fmt: skip
        text = json.dumps(about).encode()
        text += b" " * (-len(text) % 4)
        total = 12 + 8 + len(text) + 8 + len(body)
        return b"".join([struct.pack("<4sII", b"glTF", 2, total), struct.pack("<I4s", len(text), b"JSON"), text,
                         struct.pack("<I4s", len(body), b"BIN\0"), body])  # fmt: skip
