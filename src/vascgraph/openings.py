"""Suggestions for where blood enters and leaves a vessel graph."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .flow import marked_paths
from .graph import VesselGraph

VESSELS = ("arteries", "veins", "both")
_SHARE = 0.6  # ends at least this wide, as a share of the widest end of the part, are trunks
_SMALL = 0.02  # parts with a smaller share of the vessel length get no suggestion
_WIDE = (
    2.0  # with capillaries in the scan, vessels this many times wider than the usual one are not capillaries
)


@dataclass(frozen=True)
class Opening:
    """A vessel end where blood may enter or leave, as :func:`suggest_openings` gives it."""

    node: int  #: number of the node
    role: str | None  #: "source", "sink", or None when the shape cannot tell
    confidence: str  #: "high", "medium" or "low"
    reason: str  #: why, in words
    radius: float  #: vessel radius near the end, in the unit of the graph
    position: tuple[float, float, float]  #: x, y, z
    at_border: bool  #: the vessel is cut off by the border of the graph, so it goes on outside
    tree: int  #: ends with the same number are joined by wide vessels, so they have the same role


def suggest_openings(graph: VesselGraph, vessels: str = "both") -> list[Opening]:
    """Vessel ends that are likely sources and sinks, the widest first. Check them before you use them.

    The rules look at the radius near each vessel end, at whether the scan cuts the vessel off, and at which ends are
    joined by wide vessels. They run on this computer and use the graph alone, not the image.

    >>> found = vascgraph.suggest_openings(graph, "arteries")
    >>> sources = [o.node for o in found if o.role == "source"]
    >>> sinks = [o.node for o in found if o.role == "sink"]
    >>> flow = graph.directed(sources, sinks)

    Parameters
    ----------
    graph
        The vessel graph. Its :meth:`~VesselGraph.largest_part` is often the better choice.
    vessels
        What the scan shows. ``"arteries"``, as in MR or CT angiography: the wide ends are sources and the others are
        sinks. ``"veins"``, as in venography: the other way round. ``"both"``, as in microscopy with capillaries: only
        the wide ends are listed, with the role None, because the shape does not tell an artery from a vein.

    Returns
    -------
    A list of :class:`Opening`, each with ``node``, ``role``, ``confidence``, ``reason``, ``radius``, ``position``,
    ``at_border`` and ``tree``.
    """
    if vessels not in VESSELS:
        raise ValueError(f"vessels must be one of {', '.join(VESSELS)}; got {vessels!r}")
    if not graph.n_edges:
        return []
    ends, radius = _end_radii(graph)
    if not len(ends):
        return []
    border = _at_border(graph, ends, radius)
    find = _both if vessels == "both" else _one_kind
    rows = find(graph, ends, radius, border, vessels)
    rows.sort(key=lambda o: (-o.radius, o.node))
    return rows


def _at_border(graph, ends, radius):
    """Whether a vessel ends where the graph ends, so that the scan cuts it off there."""
    p = graph.positions
    room = np.minimum(p[ends] - p.min(0), p.max(0) - p[ends]).min(1)
    return room <= np.maximum(radius, 2 * (graph.voxel or 0))


def _one_kind(graph, ends, radius, border, vessels):
    """Arteries alone or veins alone: blood runs between the trunks and the thin ends."""
    trunk, twig = ("source", "sink") if vessels == "arteries" else ("sink", "source")
    part = graph.parts
    length = np.bincount(part[graph.edges[:, 0]], graph.edge_lengths, graph.n_parts)
    out = []
    for k in np.flatnonzero(length >= _SMALL * length.sum()):
        own = np.flatnonzero(part[ends] == k)
        if len(own) < 2:
            continue
        widest = radius[own].max()
        for i in own:
            share = radius[i] / widest
            wide = share >= _SHARE
            if wide:
                level = (
                    "high" if border[i] and share == 1 else "medium" if border[i] or share > 0.75 else "low"
                )
                why = "the widest end of this part" if share == 1 else "nearly as wide as the widest end"
                why += ", cut off by the border" if border[i] else ", but it ends inside the scan"
            else:
                level = "high" if share < 0.45 else "medium"
                why = f"a thinner end, {share:.0%} of the widest radius"
            out.append(
                _opening(graph, ends[i], trunk if wide else twig, level, why, radius[i], border[i], k + 1)
            )
    return out


def _both(graph, ends, radius, border, _):
    r = graph.radii[graph.edges]
    middle = r.mean(1)
    order = np.argsort(middle)
    along = np.cumsum(graph.edge_lengths[order])
    usual = float(middle[order][np.searchsorted(along, along[-1] / 2)])  # half of the length is thinner
    wide = (r > _WIDE * usual).all(1)
    a, b = graph.edges[wide].T
    n = graph.n_nodes
    tree = connected_components(coo_matrix((np.ones(len(a), "i1"), (a, b)), (n, n)), directed=False)[1]
    # an end can be thinner than its vessel, so look for the tree a little further inside
    path, start = marked_paths(graph, [])
    in_tree = np.zeros(n, bool)
    in_tree[graph.edges[wide]] = True
    home = {}
    for s, e in zip(start[:-1].tolist(), start[1:].tolist()):
        for way in (path[s:e], path[s:e][::-1]):
            inside = way[in_tree[way]]
            if len(inside):
                home[int(way[0])] = int(tree[inside[0]])
    out, names = [], {}
    for i in np.argsort(-radius, kind="stable"):
        node = int(ends[i])
        if radius[i] <= _WIDE * usual or node not in home:
            continue
        name = names.setdefault(home[node], len(names) + 1)
        why = f"{radius[i] / usual:.1f} times as wide as the usual vessel"
        why += ", cut off by the border" if border[i] else ", but it ends inside the scan"
        out.append(
            _opening(graph, node, None, "high" if border[i] else "medium", why, radius[i], border[i], name)
        )
    return out


def _opening(graph, node, role, confidence, reason, radius, border, tree):
    place = tuple(float(v) for v in graph.positions[node])
    return Opening(int(node), role, confidence, reason, float(radius), place, bool(border), int(tree))


def _end_radii(graph):
    """The vessel ends, and the radius of the vessel near each. The last nodes can be thinner than the vessel."""
    path, start = marked_paths(graph, [])
    ends, radius = [], []
    for s, e in zip(start[:-1].tolist(), start[1:].tolist()):
        for way in (path[s:e], path[s:e][::-1]):
            if graph.degrees[way[0]] != 1:
                continue
            r = graph.radii[way]
            walked = np.concatenate(
                [[0], np.cumsum(np.linalg.norm(np.diff(graph.positions[way], axis=0), axis=1))]
            )
            if graph.degrees[way[-1]] > 2:  # what lies inside the wider vessel that this one leaves
                own = walked <= max(0.0, walked[-1] - r[-1])
                r, walked = r[own], walked[own]
            ends.append(way[0])
            radius.append(np.percentile(r[walked <= 5 * r.max()], 75))
    order = np.argsort(ends)
    return np.array(ends, int)[order], np.array(radius, float)[order]
