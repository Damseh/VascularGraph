"""The vessel graph and its files."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .flow import DirectedGraph


@dataclass(eq=False)
class VesselGraph:
    """A graph of vessel centrelines.

    ``positions`` holds x, y, z for each node, from the centre of the first voxel, ``radii`` the vessel radius
    at each node, and ``edges`` pairs of node numbers. All lengths are in ``unit``.
    """

    positions: np.ndarray
    radii: np.ndarray
    edges: np.ndarray
    unit: str = "voxel"
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        self.positions = np.asarray(self.positions, float).reshape(-1, 3)
        self.radii = np.asarray(self.radii, float).reshape(-1)
        self.edges = np.asarray(self.edges, np.int32).reshape(-1, 2)
        n = len(self.positions)
        if len(self.radii) != n:
            raise ValueError(f"{n} positions but {len(self.radii)} radii")
        if len(self.edges) and (self.edges.min() < 0 or self.edges.max() >= n):
            raise ValueError("an edge names a node that does not exist")

    @property
    def n_nodes(self) -> int:
        return len(self.positions)

    @property
    def n_edges(self) -> int:
        return len(self.edges)

    @property
    def sources(self) -> list[int]:
        """Numbers of the nodes where blood enters, set by :meth:`directed` or in ``info["sources"]``."""
        return list(self.info.get("sources", []))

    @property
    def sinks(self) -> list[int]:
        """Numbers of the nodes where blood leaves, set by :meth:`directed` or in ``info["sinks"]``."""
        return list(self.info.get("sinks", []))

    @cached_property
    def degrees(self) -> np.ndarray:
        """Number of links at each node."""
        return np.bincount(self.edges.ravel(), minlength=self.n_nodes)

    @property
    def junctions(self) -> np.ndarray:
        """Numbers of the nodes where vessels branch.

        Side branches that leave within about half a vessel radius of each other count as one.
        """
        return np.flatnonzero(self.degrees > 2)

    @property
    def ends(self) -> np.ndarray:
        """Numbers of the nodes where a vessel ends."""
        return np.flatnonzero(self.degrees == 1)

    @cached_property
    def edge_lengths(self) -> np.ndarray:
        a, b = self.positions[self.edges[:, 0]], self.positions[self.edges[:, 1]]
        return np.linalg.norm(a - b, axis=1)

    @property
    def total_length(self) -> float:
        return float(self.edge_lengths.sum())

    @cached_property
    def parts(self) -> np.ndarray:
        """Number of the connected part that each node belongs to."""
        up = list(range(self.n_nodes))

        def root(a):
            while up[a] != a:
                up[a] = a = up[up[a]]
            return a

        for a, b in self.edges.tolist():
            a, b = root(a), root(b)
            if a != b:
                up[max(a, b)] = min(a, b)
        roots = np.array([root(a) for a in range(self.n_nodes)], int)
        return np.unique(roots, return_inverse=True)[1].reshape(-1)

    @property
    def n_parts(self) -> int:
        return int(self.parts.max()) + 1 if self.n_nodes else 0

    @property
    def n_loops(self) -> int:
        """Number of independent loops."""
        return self.n_edges - self.n_nodes + self.n_parts

    def vessels(self) -> list[dict]:
        """Split the graph at its junctions and ends.

        Each vessel is a dict with ``nodes`` (node numbers in order), ``length``, ``mean_radius``, ``volume``
        and ``tortuosity`` (length over the straight distance; infinite for a closed loop).
        """
        near: list[list[tuple[int, int]]] = [[] for _ in range(self.n_nodes)]
        for k, (a, b) in enumerate(self.edges.tolist()):
            near[a].append((b, k))
            near[b].append((a, k))
        used = np.zeros(self.n_edges, bool)
        out = []

        def follow(start, node, k):
            path = [start]
            while True:
                used[k] = True
                path.append(node)
                if len(near[node]) != 2 or node == start:
                    return path
                node, k = next(((n, e) for n, e in near[node] if not used[e]), (None, None))
                if node is None:
                    return path

        starts = np.flatnonzero((self.degrees != 2) & (self.degrees > 0)).tolist()
        for s in [*starts, *range(self.n_nodes)]:  # the second pass finds loops without a junction
            for n, k in near[s]:
                if not used[k]:
                    out.append(self._measure(follow(s, n, k)))
        return out

    def _measure(self, path) -> dict:
        x, r = self.positions[path], self.radii[path]
        d = np.linalg.norm(np.diff(x, axis=0), axis=1)
        length, straight = float(d.sum()), float(np.linalg.norm(x[-1] - x[0]))
        a, b = r[:-1], r[1:]
        return dict(
            nodes=np.array(path),
            length=length,
            mean_radius=float(((a + b) / 2 * d).sum() / length) if length else float(r.mean()),
            volume=float((np.pi / 3 * d * (a * a + a * b + b * b)).sum()),
            tortuosity=length / straight if straight > 0 else math.inf,
        )

    @property
    def voxel(self) -> float | None:
        """Side of the finest voxel of the volume behind this graph, or None when it is not known."""
        spacing = self.info.get("spacing")
        return float(min(spacing)) if spacing else None

    def largest_part(self) -> VesselGraph:
        """A new graph with only the largest connected part. This graph stays as it is.

        The largest part is the one with the greatest total vessel length. The small pieces that are not connected to
        it are left out. ``info["largest_part"]`` of the new graph says how many ``parts`` there were and which share
        of the vessel length was kept, as ``length_share``.
        """
        info = dict(self.info)
        if self.n_parts < 2:
            info.setdefault("largest_part", dict(parts=self.n_parts, length_share=1.0))
            return VesselGraph(self.positions, self.radii, self.edges, self.unit, info)
        lengths = np.bincount(self.parts[self.edges[:, 0]], self.edge_lengths, self.n_parts)
        inside = self.parts == lengths.argmax()
        number = np.cumsum(inside) - 1
        share = float(lengths.max() / lengths.sum()) if lengths.any() else 1.0
        from .flow import _moved

        info = _moved(info, inside, number)
        info["largest_part"] = dict(parts=self.n_parts, length_share=share)
        return VesselGraph(
            self.positions[inside],
            self.radii[inside],
            number[self.edges[inside[self.edges[:, 0]]]],
            self.unit,
            info,
        )

    def resample(self, spacing: float = 1.0, *, voxels: bool = True) -> VesselGraph:
        """A new graph with nodes at equal distances along each vessel. This graph stays as it is.

        Junctions, vessel ends, sources and sinks keep their places. The nodes between them are set on the same centreline, with
        the radius found there. A vessel must hold a whole number of steps, so its step is the nearest one to
        ``spacing`` that fits. A vessel shorter than ``spacing`` becomes one link.

        Parameters
        ----------
        spacing
            Distance between nodes, such as 0.5, 1 or 2.
        voxels
            ``spacing`` counts sides of the finest voxel. Otherwise it is a length in ``unit``.
        """
        from .flow import _moved, marked_paths

        if not (math.isfinite(spacing) and spacing > 0):
            raise ValueError(f"spacing must be above zero; got {spacing}")
        step = float(spacing)
        if voxels:
            if self.voxel is None:
                raise ValueError(
                    "the voxel size of this graph is not known: give a length, with voxels=False"
                )
            step *= self.voxel
        if not self.n_edges:
            return VesselGraph(self.positions, self.radii, self.edges, self.unit, dict(self.info))
        path, start = marked_paths(self, [*self.sources, *self.sinks])
        first, last = start[:-1], start[1:] - 1
        walked = np.concatenate([[0], np.linalg.norm(np.diff(self.positions[path], axis=0), axis=1)])
        walked[first] = 0
        walked = np.cumsum(walked)
        length = walked[last] - walked[first]
        if length.sum() / step > 2e8:
            raise ValueError("this spacing would make more than 200 million nodes")
        links = np.maximum(1, np.rint(length / step)).astype(np.int64)
        a, b = path[first], path[last]
        links[a == b] = np.maximum(links[a == b], 3)  # a loop needs three links to stay a loop
        pair = np.minimum(a, b).astype(np.int64) * self.n_nodes + np.maximum(a, b)
        _, at, many = np.unique(pair, return_inverse=True, return_counts=True)
        beside = many[at.reshape(-1)] > 1  # two vessels between the same junctions stay two
        links[beside] = np.maximum(links[beside], 2)

        keep = self.degrees != 2
        keep[a] = keep[b] = True
        number = np.cumsum(keep) - 1
        inner = links - 1
        before = np.concatenate([[0], np.cumsum(inner)])
        owner = np.repeat(np.arange(len(links)), inner)
        k = np.arange(before[-1]) - before[owner] + 1
        # one row of numbers holds all vessels, with a gap between them, so that one search places every node
        gap = np.arange(len(links)) * (step + 1.0)
        place = walked[first][owner] + gap[owner] + k * (length / links)[owner]
        line = walked + np.repeat(gap, start[1:] - first)
        middle = [np.interp(place, line, v) for v in (*self.positions[path].T, self.radii[path])]

        kept = int(keep.sum())
        nodes = np.empty(int((links + 1).sum()), np.int64)  # all nodes, vessel by vessel
        head = np.concatenate([[0], np.cumsum(links + 1)])
        inside = np.ones(len(nodes), bool)
        inside[head[:-1]] = inside[head[1:] - 1] = False
        nodes[head[:-1]], nodes[head[1:] - 1] = number[a], number[b]
        nodes[inside] = kept + np.arange(before[-1])
        joined = np.ones(len(nodes), bool)
        joined[head[1:] - 1] = False
        i = np.flatnonzero(joined)
        info = {**_moved(self.info, keep, number), "node_spacing": step}
        return VesselGraph(
            np.concatenate([self.positions[keep], np.stack(middle[:3], 1)]),
            np.concatenate([self.radii[keep], middle[3]]),
            np.stack([nodes[i], nodes[i + 1]], 1),
            self.unit,
            info,
        )

    def directed(self, sources=None, sinks=None, *, levels_from=None, notes=None) -> DirectedGraph:
        """A new graph in which every edge points the way the blood flows, with branching levels.

        Returns a :class:`~vascgraph.DirectedGraph` with the same nodes. This graph stays as it is.
        :func:`~vascgraph.suggest_openings` helps to find the sources and sinks.

        With sinks, the directions come from a pressure that is 1 at every source and 0 at every sink, in vessels with
        the resistance of their radii and lengths (Poiseuille). Networks with loops, such as capillaries, need this.
        Without sinks, blood runs away from the nearest source, which is right for a tree such as arteries in an MR
        angiogram. With sinks alone, blood runs to the nearest one, for veins, and the levels count from there.

        Parameters
        ----------
        sources
            Numbers of the nodes where blood enters. Default: those in ``info["sources"]``.
        sinks
            Numbers of the nodes where blood leaves. Default: those in ``info["sinks"]``.
        levels_from
            ``"sources"``, or ``"sinks"`` to count the branching levels from the trunk of a vein. Default: the sources,
            when there are any.
        notes
            Why these places were chosen, to save with the graph: a list of dicts with ``node``, ``reason`` and
            ``confidence`` ("high", "medium", "low" or None). Default: those in ``info["openings"]``.
        """
        from .flow import direct

        return direct(
            self,
            self.sources if sources is None else sources,
            self.sinks if sinks is None else sinks,
            levels_from,
            notes,
        )

    def add_vessel(
        self, points, radius: float | None = None, *, follow=None, dark: bool = False
    ) -> VesselGraph:
        """A new graph with one more vessel. This graph stays as it is, and its nodes keep their numbers.

        A :class:`~vascgraph.DirectedGraph` gets its directions again. When a source or sink sits at the end of a vessel that is
        made longer, it moves to the new open end. ``info["edits"]`` lists the changes, for :func:`~vascgraph.edit`.

        Parameters
        ----------
        points
            The way of the vessel, with at least two points. The first and the last can be the number of a node, which the
            vessel then joins. All others are places x, y, z, like ``positions``.
        radius
            The vessel radius, in ``unit``. Default: measured in ``follow`` when that is a vessel map. Otherwise
            taken from the vessels whose ends it joins.
        follow
            A raw image or vessel map with the same origin as the graph, as a path or a :class:`~vascgraph.Volume`. The
            vessel then follows the brightest way between the points, or the middle of the mapped vessel. Without it, the
            way is straight from point to point.
        dark
            Vessels in ``follow`` are darker than their surroundings.
        """
        from .editing import add_vessel

        return add_vessel(self, points, radius, follow=follow, dark=dark)

    def remove_vessels(self, places) -> VesselGraph:
        """A new graph without some vessels. This graph stays as it is.

        A vessel runs from one branch point or end to the next, and all of it is removed. The nodes that remain get new numbers,
        without gaps. A :class:`~vascgraph.DirectedGraph` gets its directions again.

        Parameters
        ----------
        places
            One vessel, or a list of several. A vessel is named by the number of a node inside it or at its open end, by a
            tuple of two linked nodes, or by a tuple x, y, z, a place that stands for the vessel nearest to it.
        """
        from .editing import remove_vessels

        return remove_vessels(self, places)

    def smooth(self, amount: float = 1.0) -> VesselGraph:
        """A new graph with the same nodes and links on a smooth centreline with smooth radii.

        This is the line that the browser interface draws. Junctions and radii move a little, so measure on the
        graph itself. ``amount`` sets how smooth it is: 0 changes nothing and 2 is twice as smooth as 1.
        """
        from .surface import lines

        return lines(self, amount)

    def surface(self, *, smooth: float = 1.0, fillet: float = 0.8, detail: float = 0.6):
        """The vessel walls as one closed triangle mesh, for 3D programs, printing and simulation.

        Returns a :class:`~vascgraph.SurfaceMesh`. ``smooth`` is the amount for :meth:`smooth`, ``fillet`` rounds
        the corners where vessels branch, as a share of the vessel radius, and ``detail`` is the side of
        the triangles as a share of the vessel radius: a smaller one gives more triangles, and above 1.1 nothing
        changes. Vessels that pass close by without a branch point stay separate.
        """
        from .surface import build

        return build(self, smooth, fillet, detail)

    def summary(self) -> dict:
        """The main numbers of the graph."""
        return dict(
            nodes=self.n_nodes,
            edges=self.n_edges,
            junctions=len(self.junctions),
            ends=len(self.ends),
            loops=self.n_loops,
            parts=self.n_parts,
            total_length=self.total_length,
            mean_radius=float(self.radii.mean()) if self.n_nodes else 0.0,
            unit=self.unit,
        )

    def __repr__(self):
        s = self.summary()
        return (
            f"VesselGraph({s['nodes']} nodes, {s['edges']} edges, {s['junctions']} junctions, {s['ends']} ends, "
            f"{s['loops']} loops, {s['parts']} parts, length {s['total_length']:.4g} {self.unit})"
        )

    def _columns(self) -> tuple[dict, dict]:
        """What the tables and files hold for each node and each edge besides place, radius and length."""
        if not self.sources and not self.sinks:
            return {}, {}
        role = np.full(self.n_nodes, "", "U6")
        role[self.sources], role[self.sinks] = "source", "sink"
        return dict(role=role), {}

    def to_networkx(self):
        """The graph as a networkx.Graph with x, y, z and radius on nodes and length on edges.

        A :class:`~vascgraph.DirectedGraph` becomes a networkx.DiGraph, with its levels and flow on the edges too.
        """
        try:
            import networkx as nx
        except ImportError:
            raise ImportError("this needs one more package: pip install networkx") from None
        g = (nx.DiGraph if "level" in self._columns()[1] else nx.Graph)(unit=self.unit)
        for i, ((x, y, z), r) in enumerate(zip(self.positions.tolist(), self.radii.tolist())):
            g.add_node(i, x=x, y=y, z=z, radius=r)
        g.add_edges_from(
            (a, b, dict(length=d)) for (a, b), d in zip(self.edges.tolist(), self.edge_lengths.tolist())
        )
        for name, values in self._columns()[0].items():
            nx.set_node_attributes(g, dict(enumerate(values.tolist())), name)
        for name, values in self._columns()[1].items():
            pairs = map(tuple, self.edges.tolist())
            nx.set_edge_attributes(g, dict(zip(pairs, values.tolist())), name)
        return g

    @classmethod
    def from_networkx(cls, g, unit: str | None = None) -> VesselGraph:
        """A graph from a networkx one, such as :meth:`to_networkx` or the first VascGraph makes.

        Each node needs ``x``, ``y`` and ``z``, or ``pos`` with the three. Its radius is ``radius`` or ``r``, and 0
        without either. ``unit`` replaces the ``unit`` of the networkx graph. Nodes with the ``role`` "source" or
        "sink" keep it, so that :meth:`directed` finds them.
        """
        from .convert import from_networkx

        return from_networkx(cls, g, unit)

    def to_pandas(self):
        """Three pandas tables: nodes, edges, and vessels between branch points. Needs pandas.

        The column ``vessel`` of the edges is the row of the vessel table. The tables of a
        :class:`~vascgraph.DirectedGraph` also have the levels and the flow, and its edges go ``from`` a node ``to``
        the next.
        """
        from .convert import pandas_tables

        return pandas_tables(self)

    def to_scipy(self):
        """The links as a SciPy sparse matrix of lengths, for ``scipy.sparse.csgraph`` and similar.

        It is symmetric. That of a :class:`~vascgraph.DirectedGraph` goes from the row to the column only.
        """
        from .convert import scipy_matrix

        return scipy_matrix(self)

    def _arrays(self) -> dict:
        """More arrays for the files that :func:`load` reads."""
        return {}

    def save(self, path) -> list[Path]:
        """Write the graph. The ending sets the format, and the files written are returned.

        ``.npz``      everything, for reading back with :func:`load`
        ``.csv``      two tables, NAME_nodes.csv and NAME_edges.csv
        ``.json``     nodes and edges as lists
        ``.graphml``  for Gephi, Cytoscape and similar programs (needs networkx)
        ``.vtp``      for ParaView and VTK: a line for each vessel, with the radius at each point
        ``.swc``      for programs that work on trees, in micrometres. Loops are opened, with a warning

        The files of a :class:`~vascgraph.DirectedGraph` also hold the directions, levels, flow, sources and sinks.
        An .swc file starts at the source and has no place for the rest.
        """
        path = Path(path)
        kind = path.suffix.lower()
        info = json.loads(json.dumps(self.info, default=_plain))
        of_nodes, of_edges = self._columns()
        if kind == ".npz":
            np.savez_compressed(
                path,
                positions=self.positions,
                radii=self.radii,
                edges=self.edges,
                unit=self.unit,
                info=json.dumps(info),
                **self._arrays(),
            )
        elif kind == ".csv":
            nodes, edges = (path.with_name(f"{path.stem}_{part}.csv") for part in ("nodes", "edges"))
            u = self.unit
            with open(nodes, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["id", f"x_{u}", f"y_{u}", f"z_{u}", f"radius_{u}", "degree", *of_nodes])
                w.writerows(
                    (i, *(f"{v:.6g}" for v in (*p, r)), d, *more)
                    for i, (p, r, d, *more) in enumerate(
                        zip(
                            self.positions.tolist(),
                            self.radii.tolist(),
                            self.degrees.tolist(),
                            *(_words(v) for v in of_nodes.values()),
                        )
                    )
                )
            with open(edges, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow([*(("from", "to") if of_edges else ("a", "b")), f"length_{u}", *of_edges])
                w.writerows(
                    (a, b, f"{d:.6g}", *more)
                    for (a, b), d, *more in zip(
                        self.edges.tolist(),
                        self.edge_lengths.tolist(),
                        *(_words(v) for v in of_edges.values()),
                    )
                )
            return [nodes, edges]
        elif kind == ".json":
            data = dict(
                unit=self.unit,
                positions=self.positions.tolist(),
                radii=self.radii.tolist(),
                edges=self.edges.tolist(),
                info=info,
                **{k: _listed(v) for k, v in self._arrays().items()},
            )
            path.write_text(json.dumps(data), encoding="utf-8")
        elif kind == ".graphml":
            g = self.to_networkx()
            import networkx as nx

            nx.write_graphml(g, path)
        elif kind in (".vtp", ".swc"):
            from . import convert

            (convert.write_vtp if kind == ".vtp" else convert.write_swc)(self, path)
        else:
            raise ValueError(f"cannot write {path.name}: use .npz, .csv, .json, .graphml, .vtp or .swc")
        return [path]


def load(path) -> VesselGraph:
    """Read a graph written by :meth:`VesselGraph.save` as ``.npz`` or ``.json``, or a tree from an ``.swc`` file.

    Other programs write ``.swc`` too. Its lengths are taken as micrometres, unless VascGraph wrote another unit.
    A :class:`~vascgraph.DirectedGraph` comes back as one, except from ``.swc``.
    """
    path = Path(path)
    kind = path.suffix.lower()
    if kind == ".npz":
        with np.load(path, allow_pickle=False) as z:
            return _read({k: z[k] for k in z.files}, str(z["unit"]), json.loads(str(z["info"])))
    if kind == ".json":
        d = json.loads(path.read_text(encoding="utf-8"))
        return _read(d, d["unit"], d.get("info", {}))
    if kind == ".swc":
        from .convert import read_swc

        return read_swc(VesselGraph, path)
    raise ValueError(f"cannot read {path.name}: use .npz, .json or .swc")


def _read(d, unit, info):
    if "levels" not in d:
        return VesselGraph(d["positions"], d["radii"], d["edges"], unit, info)
    from .flow import FIELDS, DirectedGraph

    more = {k: d[k] for k in FIELDS if d.get(k) is not None}
    if d.get("pressure") is not None:  # .json has no word for "not a number", and files may hold null
        more["pressure"] = [np.nan if v is None else v for v in d["pressure"]]
    return DirectedGraph(d["positions"], d["radii"], d["edges"], unit, info, **more)


def _listed(values):
    """A list for a .json file, with null where a value is missing."""
    if values.dtype.kind == "f":
        return [None if math.isnan(v) else v for v in values.tolist()]
    return values.tolist()


def _words(values):
    """A column for a .csv file: short numbers, 1 or 0 for yes or no, and nothing where a value is missing."""
    if values.dtype.kind == "f":
        return ["" if math.isnan(v) else f"{v:.6g}" for v in values.tolist()]
    return (values.astype(int) if values.dtype.kind == "b" else values).tolist()


def _plain(v):
    return v.tolist() if isinstance(v, (np.generic, np.ndarray)) else str(v)
