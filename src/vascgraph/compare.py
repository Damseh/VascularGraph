"""How well a graph agrees with a known one."""

from __future__ import annotations

import heapq

import numpy as np

from .graph import VesselGraph


class _Vessels:
    """A graph as vessels between its branch points and ends, with points along them."""

    def __init__(self, graph, step):
        from ._engine import core

        path, start = core.vessel_paths(graph.n_nodes, np.ascontiguousarray(graph.edges))
        inside = np.ones(len(path), bool)
        inside[start[1:] - 1] = False  # from the end of one vessel to the start of the next
        i = np.flatnonzero(inside)
        a, b = path[i], path[i + 1]
        vessel = np.repeat(np.arange(len(start) - 1), np.diff(start) - 1)
        length = np.linalg.norm(graph.positions[a] - graph.positions[b], axis=1)
        n = np.maximum(1, np.ceil(length / step)).astype(int)
        k = np.repeat(np.arange(len(n)), n)
        t = (np.arange(len(k)) - np.repeat(np.cumsum(n) - n, n) + 0.5) / n[k]
        a, b = a[k], b[k]
        self.points = graph.positions[a] * (1 - t[:, None]) + graph.positions[b] * t[:, None]
        self.radii = graph.radii[a] * (1 - t) + graph.radii[b] * t
        self.weights = (length / n)[k]  # the length that each point stands for
        self.along = (graph.positions[b] - graph.positions[a]) / np.maximum(length, 1e-300)[k][:, None]
        self.vessel = vessel[k]
        self.first, self.last = path[start[:-1]], path[start[1:] - 1]
        self.degrees = graph.degrees
        self.nodes = np.flatnonzero((graph.degrees != 2) & (graph.degrees > 0))

    def distance(self, points):
        """Distance from other points to these vessels, and the number of the point here that is nearest."""
        from scipy.spatial import cKDTree

        _, i = cKDTree(self.points).query(points)
        away = points - self.points[i]
        half = (
            self.weights[i] / 2
        )  # each point here stands for a piece of line, and the nearest place is on it
        slide = np.clip((away * self.along[i]).sum(1), -half, half)
        return np.linalg.norm(away - slide[:, None] * self.along[i], axis=1), i

    def per_vessel(self, values):
        """Mean of the values at the points along each vessel."""
        n = len(self.first)
        length = np.bincount(self.vessel, self.weights, n)
        total = np.bincount(self.vessel, self.weights * values, n)
        return np.divide(total, length, out=np.ones(n), where=length > 0)


def _pair_nodes(graph, truth, x, y, reach):
    """Pair the branch points and ends of two graphs one to one, the closest first.

    A branch point goes with an end only when neither has a partner of its own kind.
    """
    from scipy.spatial import cKDTree

    a, b = graph.nodes, truth.nodes
    if not len(a) or not len(b):
        return {}
    near = cKDTree(x[a]).query_ball_point(y[b], reach[b])
    j = np.repeat(np.arange(len(b)), [len(v) for v in near])
    i = np.concatenate([*near, []]).astype(int)
    distance = np.linalg.norm(x[a[i]] - y[b[j]], axis=1)
    differ = (graph.degrees[a[i]] > 2) != (truth.degrees[b[j]] > 2)
    pairs, used = {}, set()
    for k in np.lexsort((i, j, distance, differ)).tolist():
        p, q = int(a[i[k]]), int(b[j[k]])
        if p not in used and q not in pairs:
            pairs[q] = p
            used.add(p)
    return pairs


class _Core:
    """Which paired nodes are joined without passing another paired node (the core graph of NetMets)."""

    def __init__(self, vessels, name, traced, cost):
        self.near = {}
        for v in np.flatnonzero(traced).tolist():
            a, b = int(vessels.first[v]), int(vessels.last[v])
            self.near.setdefault(a, []).append((b, v))
            if a != b:
                self.near.setdefault(b, []).append((a, v))
        self.name, self.cost = name, cost.tolist()

    def joined(self):
        """All joined pairs of names, the smaller name first."""
        pairs, seen = set(), set()
        for node, links in self.near.items():
            if node in self.name:
                for other, _ in links:
                    if other in self.name:
                        pairs.add(tuple(sorted((self.name[node], self.name[other]))))
            elif node not in seen:
                seen.add(node)
                stack, around = [node], set()
                while stack:
                    for other, _ in self.near[stack.pop()]:
                        if other in self.name:
                            around.add(self.name[other])
                        elif other not in seen:
                            seen.add(other)
                            stack.append(other)
                around = sorted(around)
                pairs.update((a, b) for i, a in enumerate(around) for b in around[i + 1 :])
        return pairs

    def routes(self, start, end):
        """Routes between two nodes that share no vessel, the best one first, each as a list of vessels."""
        if start == end:  # vessels that come back to the branch point they left
            loops = {v for other, v in self.near[start] if other == start}
            return [[v] for v in sorted(loops, key=lambda v: self.cost[v])]
        used, out = set(), []
        while True:
            best, before, heap = {start: 0.0}, {}, [(0.0, start)]
            while heap and heap[0][1] != end:
                d, node = heapq.heappop(heap)
                if d > best[node]:
                    continue
                for other, v in self.near[node]:
                    e = d + self.cost[v]
                    passable = other == end or other not in self.name
                    if passable and v not in used and e < best.get(other, np.inf):
                        best[other], before[other] = e, (node, v)
                        heapq.heappush(heap, (e, other))
            if not heap:
                return out
            route, node = [], end
            while node != start:
                node, v = before[node]
                route.append(v)
            used.update(route)
            out.append(route)


def _connections(graph, truth, pairs, near_g, near_t, cost_g, cost_t):
    """For each vessel of both graphs, whether the other graph makes the same connection."""
    traced = near_g >= 0.5, near_t >= 0.5
    sides = (
        _Core(graph, {p: q for q, p in pairs.items()}, traced[0], cost_g),
        _Core(truth, {q: q for q in pairs}, traced[1], cost_t),
    )
    good = [np.zeros(len(t), bool) for t in traced]
    for a, b in sides[0].joined() & sides[1].joined():
        g, t = sides[0].routes(pairs[a], pairs[b]), sides[1].routes(a, b)
        for r, s in zip(g, t):  # two vessels between the same places need two in the other graph
            good[0][r] = True
            good[1][s] = True
    for ok, close, v in zip(good, traced, (graph, truth)):
        ring = v.degrees[v.first] == 2  # a closed loop without a branch point has no node to pair
        ok[ring] = close[ring]
    return good


def compare(graph: VesselGraph, truth: VesselGraph, *, tolerance: float | None = None) -> dict:
    """Compare a graph with a known one of the same volume, such as one made from a hand-drawn vessel map.

    The result has the measures of the VascGraph paper (IEEE TMI 2021) next to simple shares. All are taken along
    the centrelines, so the number and the spacing of the nodes do not matter.

    Parameters
    ----------
    tolerance
        Largest distance, in the unit of the graphs, at which two places count as the same. It is also the sigma
        of NetMets. Default: the vessel radius in ``truth`` at that place, and at least 2 voxels.

    Returns
    -------
    A dict. All shares are between 0 and 1.

    ``precision``           share of the length of ``graph`` that lies on a vessel of ``truth``
    ``recall``              share of the length of ``truth`` that ``graph`` found
    ``f1``                  the two in one number
    ``distance``            mean distance between the centrelines, where they agree
    ``radius_error``        mean difference of the radii there, as a share of the true radius (nan without radii)
    ``radius_rmse``         root mean square difference of the radii there, in the unit of the graphs
    ``junction_precision``  share of the branch points of ``graph`` that are in ``truth``
    ``junction_recall``     share of the branch points of ``truth`` that ``graph`` found
    ``gfnr``                geometric false negative rate: how far ``truth`` is from ``graph``, 0 is best
    ``gfpr``                geometric false positive rate: how far ``graph`` is from ``truth``, 0 is best
    ``cfnr``                share of the vessels of ``truth`` whose connection is missing in ``graph``
    ``cfpr``                share of the vessels of ``graph`` whose connection is not in ``truth``

    The last four are those of NetMets (Mayerich et al. 2012). ``radius_error`` is the mean absolute percentage
    error of the paper, as a share.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching
    from scipy.spatial import cKDTree

    if graph.unit != truth.unit:
        raise ValueError(f"the graphs have different length units: {graph.unit} and {truth.unit}")
    if not graph.n_edges or not truth.n_edges:
        raise ValueError("both graphs need at least one link")
    voxel = graph.voxel or truth.voxel
    if tolerance is None:
        if voxel is None:
            raise ValueError("the voxel size of these graphs is not known: give a tolerance")
        least, share, step = 2 * voxel, 1.0, voxel / 2
    elif tolerance > 0:
        least, share, step = float(tolerance), 0.0, min(tolerance / 4, voxel or tolerance)
    else:
        raise ValueError(f"tolerance must be above zero; got {tolerance}")

    ours, known = _Vessels(graph, step), _Vessels(truth, step)
    p, r, w = ours.points, ours.radii, ours.weights
    q, s, v = known.points, known.radii, known.weights
    if not w.sum() or not v.sum():
        raise ValueError("both graphs need vessels with a length above zero")
    d, i = known.distance(p)
    e, _ = ours.distance(q)
    reach_g, reach_t = np.maximum(least, share * s[i]), np.maximum(least, share * s)
    right, found = d <= reach_g, e <= reach_t
    precision, recall = float(w[right].sum() / w.sum()), float(v[found].sum() / v.sum())

    measured = right & (s[i] > 0)
    radius = dict(radius_error=float("nan"), radius_rmse=float("nan"))
    if measured.any() and graph.radii.any():
        mine, true, length = r[measured], s[i][measured], w[measured]
        radius["radius_error"] = float(np.average(abs(mine - true) / true, weights=length))
        radius["radius_rmse"] = float(np.average((mine - true) ** 2, weights=length) ** 0.5)

    a, b = graph.junctions, truth.junctions
    pairs = 0
    if len(a) and len(b):
        reach = np.maximum(least, share * truth.radii[b])
        near = cKDTree(graph.positions[a]).query_ball_point(truth.positions[b], reach)
        many = [len(x) for x in near]
        col, row = np.concatenate([*near, []]).astype(int), np.repeat(np.arange(len(b)), many)
        links = coo_matrix((np.ones(len(col), "i1"), (row, col)), (len(b), len(a))).tocsr()
        pairs = int((maximum_bipartite_matching(links) >= 0).sum())  # each branch point counts once

    off_g, off_t = (1 - np.exp(-(x**2) / (2 * y**2)) for x, y in ((d, reach_g), (e, reach_t)))
    same = _pair_nodes(ours, known, graph.positions, truth.positions, np.maximum(least, share * truth.radii))
    far = [
        np.bincount(x.vessel, x.weights * (y + 1e-3), len(x.first))
        for x, y in ((ours, off_g), (known, off_t))
    ]
    joined_g, joined_t = _connections(
        ours, known, same, ours.per_vessel(right), known.per_vessel(found), *far
    )
    return dict(
        precision=precision,
        recall=recall,
        f1=2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        distance=float(np.average(d[right], weights=w[right])) if right.any() else float("nan"),
        **radius,
        junction_precision=pairs / len(a) if len(a) else float("nan"),
        junction_recall=pairs / len(b) if len(b) else float("nan"),
        gfnr=float(np.average(off_t, weights=v)),
        gfpr=float(np.average(off_g, weights=w)),
        cfnr=float(1 - joined_t.mean()),
        cfpr=float(1 - joined_g.mean()),
    )
