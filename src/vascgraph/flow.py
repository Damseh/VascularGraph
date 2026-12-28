"""From a graph and its sources to a directed graph with branching levels. Reached through :class:`VesselGraph`."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from ._engine import core
from .graph import VesselGraph

FIELDS = ("levels", "carries", "certain", "flow", "pressure")


@dataclass(eq=False)
class DirectedGraph(VesselGraph):
    """A graph in which every edge points the way the blood flows. :meth:`VesselGraph.directed` makes it.

    It holds the same nodes as the graph it was made from, and each row of ``edges`` goes from the upstream node to the
    downstream node. For each edge there is also:

    ``levels``    the branching level: 1 for a vessel that leaves a source, and one more after each branch point.
                  0 where no source is connected. ``info["levels_from"]`` tells when they count from the sinks
    ``carries``   False in a dead end, where no blood can flow because no path from a source to a sink goes through it
    ``certain``   True where the sources and sinks alone fix the direction. In a loop it also depends on the radii,
                  or without sinks on the distances, so there it is an estimate
    ``flow``      share of all the blood that takes this edge, from 0 to 1, or None without sinks

    ``pressure`` holds a number for each node, 1 at the sources and 0 at the sinks, or None without sinks.
    Flow and pressure come from a simple model that sets the directions. They do not replace a simulation.

    ``info["openings"]`` holds why each source and sink was chosen, when that was noted: a
    list of dicts with ``node``, ``role``, ``reason`` and ``confidence``. All of this is kept by :meth:`save`.
    """

    levels: np.ndarray = None
    carries: np.ndarray = None
    certain: np.ndarray = None
    flow: np.ndarray | None = None
    pressure: np.ndarray | None = None

    def __post_init__(self):
        super().__post_init__()
        m = self.n_edges
        self.levels = np.zeros(m, "i4") if self.levels is None else np.asarray(self.levels, "i4")
        self.carries = np.ones(m, bool) if self.carries is None else np.asarray(self.carries, bool)
        self.certain = np.zeros(m, bool) if self.certain is None else np.asarray(self.certain, bool)
        for name in ("flow", "pressure"):
            if getattr(self, name) is not None:
                setattr(self, name, np.asarray(getattr(self, name), float))
        if not len(self.levels) == len(self.carries) == len(self.certain) == m:
            raise ValueError("levels, carries and certain need one value for each edge")

    @property
    def node_levels(self) -> np.ndarray:
        """The branching level at each node: the smallest of its vessels, and 0 where no source is connected."""
        out = np.full(self.n_nodes, np.iinfo("i4").max, "i4")
        reached = self.levels > 0
        np.minimum.at(out, self.edges[reached].ravel(), np.repeat(self.levels[reached], 2))
        out[out == np.iinfo("i4").max] = 0
        return out

    def summary(self) -> dict:
        """The main numbers of the graph, with shares of the vessel length."""
        d, total = self.edge_lengths, self.total_length or 1.0
        reached = self.levels > 0
        return dict(
            super().summary(),
            sources=len(self.sources),
            sinks=len(self.sinks),
            levels=int(self.levels.max(initial=0)),
            reached_share=float(d[reached].sum() / total),
            carries_share=float(d[reached & self.carries].sum() / total),
            certain_share=float(d[self.certain].sum() / total),
        )

    def __repr__(self):
        s = self.summary()
        return (
            f"DirectedGraph({s['nodes']} nodes, {s['edges']} edges, {s['sources']} sources, {s['sinks']} sinks, "
            f"{s['levels']} levels, {s['reached_share']:.0%} of the vessel length reached)"
        )

    def _columns(self):
        nodes, edges = super()._columns()
        nodes["level"] = self.node_levels
        edges.update(level=self.levels, carries=self.carries, certain=self.certain)
        if self.flow is not None:
            edges["flow"] = self.flow
        if self.pressure is not None:
            nodes["pressure"] = self.pressure
        return nodes, edges

    def _arrays(self):
        return {k: getattr(self, k) for k in FIELDS if getattr(self, k) is not None}

    def without_dead_ends(self) -> VesselGraph:
        """A new graph with only the vessels that carry blood from a source to a sink, for a simulation.

        It has no direction yet: call :meth:`directed` on it. It needs sinks, because without them every
        vessel end counts as a place where blood leaves.
        """
        if not self.sinks or not self.sources:
            raise ValueError("this needs sources and sinks")
        keep = self.carries & (self.levels > 0)
        inside = np.zeros(self.n_nodes, bool)
        inside[self.edges[keep]] = True
        number = np.cumsum(inside) - 1
        info = _moved(self.info, inside, number)
        return VesselGraph(
            self.positions[inside], self.radii[inside], number[self.edges[keep]], self.unit, info
        )


def marked_paths(graph: VesselGraph, marked):
    """The nodes along each vessel, one vessel after the other, and where each one starts.

    Vessels end at branch points, at vessel ends, and at the ``marked`` nodes too.
    """
    if not graph.n_edges:
        return np.zeros(0, int), np.zeros(1, int)
    path, start = core.vessel_paths(graph.n_nodes, np.ascontiguousarray(graph.edges))
    if not len(marked):
        return path, start
    cut = np.zeros(graph.n_nodes, bool)
    cut[marked] = True
    inner = cut[path]
    inner[start[:-1]] = inner[start[1:] - 1] = False
    if not inner.any():
        return path, start
    twice = np.repeat(np.arange(len(path)), 1 + inner)  # the node ends one vessel and starts the next
    moved = np.arange(len(path)) + np.cumsum(inner) - inner  # the first copy of each
    begins = np.concatenate([moved[start[:-1]], moved[inner] + 1])
    return path[twice], np.append(np.sort(begins), len(twice))


def directed_paths(graph: DirectedGraph):
    """Like :func:`marked_paths`, with the nodes in the order of the blood, and the row of one edge of each."""
    into = np.bincount(graph.edges[:, 1], minlength=graph.n_nodes)
    turn = np.flatnonzero((graph.degrees == 2) & (into != 1))  # where blood from two sides meets, or parts
    path, start = marked_paths(graph, [*graph.sources, *graph.sinks, *turn.tolist()])
    if not graph.n_edges:
        return path, start, np.zeros(0, int)
    first, last = start[:-1], start[1:] - 1
    steps = np.ones(len(path), bool)
    steps[last] = False
    at = np.flatnonzero(steps)
    row = _edge_rows(graph, path[at], path[at + 1])
    whole = np.empty(len(path), np.int64)
    whole[at] = row
    head = whole[first]
    back = graph.edges[head, 0] != path[first]
    many = np.diff(start)
    owner = np.repeat(np.arange(len(first)), many)
    k = np.arange(len(path))
    return path[np.where(back[owner], (first + last)[owner] - k, k)], start, head


def direct(graph: VesselGraph, sources, sinks, levels_from=None, notes=None) -> DirectedGraph:
    sources, sinks = check_marks(graph, sources, sinks)
    if not sources and not sinks:
        raise ValueError("give at least one source, the node where blood enters")
    given = dict(sources=sources, sinks=sinks)
    levels_from = levels_from or ("sources" if sources else "sinks")
    if levels_from not in given:
        raise ValueError(f"levels_from must be 'sources' or 'sinks'; got {levels_from!r}")
    if not given[levels_from]:
        raise ValueError(f"levels cannot count from the {levels_from}, because there are none")
    info = {**graph.info, **given, "levels_from": levels_from}
    if notes is not None:
        info["openings"] = check_notes(notes, sources, sinks)
    elif "openings" in info:  # the notes on sources and sinks that are still the same
        info["openings"] = [o for o in info["openings"] if o["node"] in given.get(o["role"] + "s", [])]
    if not graph.n_edges:
        return DirectedGraph(graph.positions, graph.radii, graph.edges, graph.unit, info)
    if not sources:  # veins that join: the same from the other side
        back = _solve(graph, sinks, [])
        return DirectedGraph(
            graph.positions, graph.radii, back["edges"][:, ::-1], graph.unit, info,
            back["levels"], back["carries"], back["certain"],
        )  # fmt: skip
    found = _solve(graph, sources, sinks, levels_from == "sinks")
    if sinks and not found["carries"].any():
        warnings.warn("no source is connected to a sink, so no blood can flow", stacklevel=3)
    return DirectedGraph(graph.positions, graph.radii, unit=graph.unit, info=info, **found)


def check_marks(graph, sources, sinks):
    """Both lists as plain sorted numbers without repeats."""
    out = []
    for name, given in (("sources", sources), ("sinks", sinks)):
        nodes = np.atleast_1d(np.asarray([] if given is None else given))
        if len(nodes) and nodes.dtype.kind not in "iu":
            raise TypeError(f"{name} must be node numbers")
        nodes = np.unique(nodes.astype(np.int64))
        if len(nodes) and (nodes[0] < 0 or nodes[-1] >= graph.n_nodes):
            raise ValueError(f"{name}: there is no node {nodes[0] if nodes[0] < 0 else nodes[-1]}")
        alone = nodes[graph.degrees[nodes] == 0]
        if len(alone):
            raise ValueError(f"{name}: node {alone[0]} has no vessel")
        out.append(nodes.tolist())
    both = sorted(set(out[0]) & set(out[1]))
    if both:
        raise ValueError(f"node {both[0]} cannot be a source and a sink")
    return out


def check_notes(notes, sources, sinks):
    """The notes on these sources and sinks, each with the role that its node has."""
    role = {**dict.fromkeys(sources, "source"), **dict.fromkeys(sinks, "sink")}
    return [
        dict(node=int(o["node"]), role=role[o["node"]], reason=str(o.get("reason") or "")[:500],
             confidence=o["confidence"] if o.get("confidence") in ("high", "medium", "low") else None)
        for o in notes if o["node"] in role
    ]  # fmt: skip


def _moved(info, inside, number):
    """The info of a graph that keeps only some nodes, with the new numbers of its sources and sinks."""
    info = dict(info)
    for name in ("sources", "sinks"):
        if name in info:
            info[name] = [int(number[n]) for n in info[name] if inside[n]]
    if "openings" in info:
        info["openings"] = [
            dict(o, node=int(number[o["node"]])) for o in info["openings"] if inside[o["node"]]
        ]
    return info


def _solve(graph, sources, sinks, from_sinks=False):
    path, start = marked_paths(graph, [*sources, *sinks])
    first, last = start[:-1], start[1:] - 1
    ring = path[first] == path[last]
    if ring.any():  # blood that enters a ring at one place runs both ways round to the middle
        middle = path[(first + last)[ring] // 2]
        path, start = marked_paths(graph, [*sources, *sinks, *middle.tolist()])
        first, last = start[:-1], start[1:] - 1
    n_seg = len(first)
    steps = np.ones(len(path), bool)
    steps[last] = False
    at = np.flatnonzero(steps)  # a step goes from here to the next place
    owner = np.repeat(np.arange(n_seg), last - first)
    p, q = path[at], path[at + 1]
    row = _edge_rows(graph, p, q)

    d = np.linalg.norm(graph.positions[p] - graph.positions[q], axis=1)
    length = np.bincount(owner, d, n_seg)
    seen = graph.radii[graph.radii > 0]
    least = 0.05 * float(np.median(seen)) if len(seen) else 1.0
    r0, r1 = np.maximum(graph.radii[p], least), np.maximum(graph.radii[q], least)
    # Poiseuille: the resistance of a cone is the length times the mean of 1 / r^4
    resistance = np.bincount(owner, d * (r0 * r0 + r0 * r1 + r1 * r1) / (3 * r0**3 * r1**3), n_seg)

    keys, ends = np.unique(np.stack([path[first], path[last]], 1), return_inverse=True)
    ends = ends.reshape(-1, 2)
    a, b = ends.T
    n = len(keys)
    src, snk = np.searchsorted(keys, sources), np.searchsorted(keys, sinks)

    far = _distance(n, a, b, length, src)
    reached = np.isfinite(far[a])
    # without a better reason, blood runs from the end that is nearer to a source
    forward = (far[a] < far[b]) | ((far[a] == far[b]) & (a < b))
    pressure = flow = None
    if len(snk):
        carries = _between(n, a, b, src, snk)
        pressure, flow = _poiseuille(n, a, b, resistance, src, snk, carries)
        clear = flow != 0
        forward = np.where(clear, flow > 0, forward)
    else:
        carries = reached.copy()
    certain = _forced(n, a, b, src, snk) & carries
    up, down = np.where(forward, a, b), np.where(forward, b, a)
    if from_sinks:
        level = _levels(n, down, up, snk, np.isfinite(_distance(n, a, b, length, snk))[a])
    else:
        level = _levels(n, up, down, src, reached)

    turned = forward[owner]
    edges = np.empty_like(graph.edges)
    edges[row] = np.where(turned[:, None], np.stack([p, q], 1), np.stack([q, p], 1))
    spread = lambda v: _put(row, v[owner])
    out = dict(edges=edges, levels=spread(level), carries=spread(carries), certain=spread(certain))
    if flow is not None:
        out["flow"] = spread(np.abs(flow))
        out["pressure"] = _node_pressure(
            graph, path, start, pressure[a], pressure[b], d, r0, r1, at, resistance
        )
    return out


def _put(row, values):
    out = np.empty(len(row), values.dtype)
    out[row] = values
    return out


def _edge_rows(graph, p, q):
    """The row in ``graph.edges`` of each step. Every edge is taken by exactly one step."""
    n = graph.n_nodes
    e = graph.edges.astype(np.int64)
    key = lambda a, b: np.minimum(a, b) * n + np.maximum(a, b)
    mine, theirs = key(p.astype(np.int64), q.astype(np.int64)), key(e[:, 0], e[:, 1])
    row = np.empty(len(mine), np.int64)
    row[np.argsort(mine, kind="stable")] = np.argsort(theirs, kind="stable")
    return row


def _distance(n, a, b, length, src):
    if not len(src):
        return np.full(n, np.inf)
    low, high = np.minimum(a, b), np.maximum(a, b)
    order = np.lexsort((length, high, low))
    low, high, length = low[order], high[order], length[order]
    one = np.ones(len(low), bool)
    one[1:] = (np.diff(low) != 0) | (np.diff(high) != 0)  # the shorter of two vessels between the same points
    one &= low != high
    w = coo_matrix((np.maximum(length[one], 1e-12), (low[one], high[one])), (n, n)).tocsr()
    return dijkstra(w, directed=False, indices=np.unique(src), min_only=True)


def _levels(n, up, down, src, reached):
    """One more after each branch point, going with the blood. The smallest number counts."""
    level = np.zeros(len(up), "i4")
    order = np.argsort(up, kind="stable")
    cut = np.searchsorted(up[order], np.arange(n + 1))
    both = np.concatenate([up, down])
    whole = np.tile(np.arange(len(up)), 2)
    near = np.argsort(both, kind="stable")
    near_cut = np.searchsorted(both[near], np.arange(n + 1))
    done = np.zeros(n, bool)
    now, k = np.unique(src), 0
    while len(now):
        done[now] = True
        k += 1
        out = _rows(order, cut, now)
        out = out[level[out] == 0]
        level[out] = k
        now = np.unique(down[out])
        now = now[~done[now]]
        if not len(now):
            # places that the directions do not lead to, which equal pressures can cause
            left = np.flatnonzero(reached & (level == 0))
            touch = left[done[up[left]] | done[down[left]]]
            if len(touch):
                known = _rows(whole[near], near_cut, np.unique(np.concatenate([up[touch], down[touch]])))
                k = int(level[known].max())
                level[touch] = k + 1
                now = np.unique(np.concatenate([up[touch], down[touch]]))
                now, k = now[~done[now]], k + 1
    return level


def _rows(order, cut, nodes):
    many = cut[nodes + 1] - cut[nodes]
    shift = np.repeat(cut[nodes] - np.concatenate([[0], np.cumsum(many)[:-1]]), many)
    return order[shift + np.arange(many.sum())]


def _walk(n, a, b, roots, visit):
    """Depth-first search without recursion. ``visit(edge, parent, child, bridge, edges)`` is called as each child is
    finished, with ``edges`` the list of its block when the parent separates it from the rest, and otherwise None."""
    near = [[] for _ in range(n)]
    for k, (i, j) in enumerate(zip(a.tolist(), b.tolist())):
        if i != j:
            near[i].append((j, k))
            near[j].append((i, k))
    when, low = [0] * n, [0] * n
    clock = 0
    for root in roots:
        if when[root]:
            continue
        clock += 1
        when[root] = low[root] = clock
        stack, trail = [(root, -1, iter(near[root]))], []
        while stack:
            node, came, rest = stack[-1]
            for other, k in rest:
                if k == came:
                    continue
                if not when[other]:
                    trail.append(k)
                    clock += 1
                    when[other] = low[other] = clock
                    stack.append((other, k, iter(near[other])))
                    break
                if when[other] < when[node]:
                    trail.append(k)
                    low[node] = min(low[node], when[other])
            else:
                stack.pop()
                if stack:
                    parent = stack[-1][0]
                    low[parent] = min(low[parent], low[node])
                    block = None
                    if low[node] >= when[parent]:
                        at = len(trail) - 1
                        while trail[at] != came:
                            at -= 1
                        block = trail[at:]
                        del trail[at:]
                    visit(came, parent, node, low[node] > when[parent], block)


def _between(n, a, b, src, snk):
    """Which vessels lie on a path from a source to a sink that passes no place twice."""
    join = np.arange(n + 2)
    join[src], join[snk] = n, n + 1
    out = np.zeros(len(a), bool)
    # one more link between the two sides: the vessels that share a loop with it are the ones
    first, second = np.append(n, join[a]), np.append(n + 1, join[b])

    def visit(edge, parent, child, bridge, block):
        if block and block[0] == 0:
            out[np.array(block[1:], int) - 1] = True

    _walk(n + 2, first, second, [n], visit)
    return out


def _forced(n, a, b, src, snk):
    """Vessels whose direction is fixed, because all blood from one side to the other has to pass them."""
    is_src, is_snk = np.zeros(n, "i8"), np.zeros(n, "i8")
    is_src[src], is_snk[snk] = 1, 1
    part = connected_components(coo_matrix((np.ones(len(a), "i1"), (a, b)), (n, n)), directed=False)[1]
    s, t = np.bincount(part, is_src)[part].astype("i8"), np.bincount(part, is_snk)[part].astype("i8")
    below = [is_src.tolist(), is_snk.tolist()]
    found = []

    def visit(edge, parent, child, bridge, block):
        for v in below:
            v[parent] += v[child]
        if bridge:
            found.append((edge, child))

    _walk(n, a, b, np.unique(src).tolist(), visit)
    out = np.zeros(len(a), bool)
    if found:
        edge, child = np.array(found).T
        s1, t1 = np.array(below)[:, child] > 0  # sources and sinks beyond the vessel, and on this side
        s0, t0 = s[child] > np.array(below[0])[child], t[child] > np.array(below[1])[child]
        out[edge] = (s1 & t0 & ~(t1 & s0)) | (s0 & t1 & ~(t0 & s1)) if len(snk) else s1 != s0
    return out


def _poiseuille(n, a, b, resistance, src, snk, carries):
    """Pressures and flows with 1 at the sources, 0 at the sinks and constant viscosity."""
    from scipy.sparse.linalg import spsolve

    pressure = np.full(n, np.nan)
    pressure[src], pressure[snk] = 1.0, 0.0
    flow = np.zeros(len(a))
    k = np.flatnonzero(carries)
    if not len(k):
        return pressure, flow
    i, j = a[k], b[k]
    # vessels without length join their ends almost without resistance
    g = 1 / np.maximum(resistance[k], 1e-9 * float(np.median(resistance[k])) + 1e-300)
    g /= np.median(g)
    used = np.zeros(n, bool)
    used[i] = used[j] = True
    free = used.copy()
    free[src] = free[snk] = False
    if free.any():
        number = np.cumsum(free) - 1
        m = int(free.sum())
        both = free[i] & free[j]
        fi, fj = free[i], free[j]
        diagonal = np.bincount(number[i[fi]], g[fi], m) + np.bincount(number[j[fj]], g[fj], m)
        x, y = number[i[both]], number[j[both]]
        rows = np.concatenate([np.arange(m), x, y])
        cols = np.concatenate([np.arange(m), y, x])
        matrix = coo_matrix((np.concatenate([diagonal, -g[both], -g[both]]), (rows, cols)), (m, m)).tocsc()
        given = np.where(free, 0, np.nan_to_num(pressure))
        right = np.zeros(m) + np.bincount(number[i[fi]], g[fi] * given[j[fi]], m)
        right += np.bincount(number[j[fj]], g[fj] * given[i[fj]], m)
        pressure[free] = spsolve(matrix, right, permc_spec="MMD_AT_PLUS_A")
    q = g * (pressure[i] - pressure[j])
    is_src = np.zeros(n, bool)
    is_src[src] = True
    inflow = np.abs(q[is_src[i] | is_src[j]]).sum()
    q /= inflow or 1.0
    q[np.abs(q) < 1e-12] = 0  # rounding, not flow
    flow[k] = q
    return pressure, flow


def _node_pressure(graph, path, start, p0, p1, d, r0, r1, at, resistance):
    """The pressure at every node, from those at the two ends of its vessel."""
    part = np.zeros(len(path))
    part[at + 1] = d * (r0 * r0 + r0 * r1 + r1 * r1) / (3 * r0**3 * r1**3)
    walked = np.cumsum(part)
    owner = np.repeat(np.arange(len(p0)), np.diff(start))
    walked -= walked[start[:-1]][owner]
    share = walked / np.maximum(resistance[owner], 1e-300)
    out = np.full(graph.n_nodes, np.nan)
    out[path] = p0[owner] + np.minimum(share, 1) * (p1 - p0)[owner]
    return out
