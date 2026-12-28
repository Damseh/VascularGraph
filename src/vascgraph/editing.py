"""Changes made by hand to a vessel map or a graph. The browser interface and ``vascgraph edit`` use these functions.

A change is a small dict that can be saved as JSON, so that :func:`edit` can make the same changes again.
"""

from __future__ import annotations

import json
import math
import os
import warnings
from pathlib import Path

import numpy as np

from .graph import VesselGraph
from .io import Volume, read_volume

_AXES = "xyz"
_MOST_TRACED = 300_000  # voxels in which a path is searched; more are joined into larger ones
_NEAR = np.ones((3, 3, 3), bool)  # voxels that touch at a corner belong together


# ---- the vessel map


def paint(vessels, points, radius: float, *, erase: bool = False, flat: str | None = None) -> Volume:
    """Add voxels to a vessel map with a round brush, or take them away. Returns a new map of 0 and 1.

    Parameters
    ----------
    vessels
        A path, a :class:`Volume` or an array. Voxels above 0 are vessel.
    points
        One place x, y, z, or several that the brush passes in a straight line from one to the next. They count from the
        centre of the first voxel, in the unit of the voxel size, like ``graph.positions``.
    radius
        Of the brush, in the same unit. The voxels nearest to the line are always changed.
    erase
        Take the voxels away.
    flat
        ``"x"``, ``"y"`` or ``"z"`` changes only the slice across this axis that is nearest to each point.
    """
    return edit(vessels, [_stroke(points, radius, erase, flat)])


def remove_piece(vessels, point) -> Volume:
    """A copy of a vessel map without the connected piece at ``point``, a place x, y, z as in :func:`paint`."""
    return edit(vessels, [dict(do="remove piece", at=_place(point))])


def edit(target, edits):
    """Make saved changes again, on a vessel map or on a graph. The original stays as it is.

    Parameters
    ----------
    target
        A :class:`VesselGraph`, or a vessel map as a path, a :class:`Volume` or an array.
    edits
        A list of changes, or a ``.json`` file or dict that holds one as ``"map"`` or ``"graph"``. The browser interface saves
        such a file, and ``graph.info["edits"]`` holds the changes that were made to a graph.
    """
    is_graph = isinstance(target, VesselGraph)
    if isinstance(edits, (str, os.PathLike)):
        edits = json.loads(Path(edits).read_text(encoding="utf-8"))
    if isinstance(edits, dict):
        edits = edits.get("graph" if is_graph else "map", [])
    if not isinstance(edits, (list, tuple)) or not all(isinstance(e, dict) for e in edits):
        raise ValueError("this is not a list of changes")
    if is_graph:
        for e in edits:
            target = change_graph(target, e)
        return target
    if isinstance(target, (str, os.PathLike)):
        target = read_volume(target)
    elif not isinstance(target, Volume):
        target = Volume(np.asarray(target))
    out = as_map(target)
    for e in edits:
        change_map(out.data, out.spacing or (1.0, 1.0, 1.0), e)
    return out


def as_map(volume: Volume, threshold: float = 0) -> Volume:
    """A copy that holds 1 in the vessels and 0 elsewhere, and that can be changed."""
    data = (np.asarray(volume.data) > threshold).astype("u1")
    return Volume(data, volume.spacing, volume.unit, volume.name, _place=volume._place)


def _stroke(points, radius, erase=False, flat=None) -> dict:
    p = np.asarray(points, float)
    if p.size == 0 or p.ndim > 2 or p.shape[-1] != 3 or not np.isfinite(p).all():
        raise ValueError("points must be places with three numbers, x, y, z")
    radius = float(radius)
    if not (math.isfinite(radius) and radius > 0):
        raise ValueError(f"the radius of the brush must be above zero; got {radius}")
    if flat not in (None, "x", "y", "z"):
        raise ValueError(f"flat must be 'x', 'y' or 'z'; got {flat!r}")
    out = dict(do="erase" if erase else "paint", points=p.reshape(-1, 3).tolist(), radius=radius)
    return {**out, "flat": flat} if flat else out


def change_map(data, spacing, e):
    """Make one change in the array of a vessel map itself.

    Returns the box that holds every changed voxel, as three slices, and what was in it before, or None when nothing changed.
    """
    do = e.get("do")
    if do in ("paint", "erase"):
        e = _stroke(e["points"], e["radius"], do == "erase", e.get("flat"))
        box, inside = _brushed(data.shape, spacing, np.array(e["points"]), e["radius"], e.get("flat"))
    elif do == "remove piece":
        box, inside = _piece(data, spacing, e["at"])
    else:
        raise ValueError(f"a vessel map has no change called {do!r}")
    if box is None:
        return None
    part, value = data[box], int(do == "paint")
    inside &= (part > 0) != bool(value)
    if not inside.any():
        return None
    small = tuple(_span(inside.any(tuple(j for j in range(3) if j != k))) for k in range(3))
    box = tuple(slice(b.start + s.start, b.start + s.stop) for b, s in zip(box, small))
    before = data[box].copy()
    data[box][inside[small]] = value
    return box, before


def _span(found):
    at = np.flatnonzero(found)
    return slice(int(at[0]), int(at[-1]) + 1)


def _brushed(shape, spacing, points, radius, flat):
    """The voxels under a brush, as a box and what of it is inside. Arrays run z, y, x and places x, y, z."""
    size, side = np.array(shape[::-1]), np.array(spacing, float)
    if flat:
        k = _AXES.index(flat)
        points = points.copy()
        points[:, k] = np.rint(points[:, k] / side[k]) * side[k]
    reach = np.full(3, radius)
    if flat:
        reach[k] = 0
    # what lies outside the volume cannot be painted, and must not cost time
    low = np.clip(np.ceil((points.min(0) - reach) / side - 0.5).astype(int), 0, size)
    high = np.clip(np.floor((points.max(0) + reach) / side + 0.5).astype(int) + 1, 0, size)
    if (high <= low).any():
        return None, None
    inside = np.zeros((high - low)[::-1], bool)
    pairs = list(zip(points[:-1], points[1:])) or [(points[0], points[0])]
    for a, b in pairs:
        length = float(np.linalg.norm(b - a))
        # short pieces keep the box around a slanted line small
        n = max(1, math.ceil(length / max(4 * radius, 16 * side.min())))
        cuts = a + (b - a) * np.linspace(0, 1, n + 1)[:, None]
        for p, q in zip(cuts[:-1], cuts[1:]):
            lo = np.maximum(low, np.ceil((np.minimum(p, q) - reach) / side - 1e-9).astype(int))
            hi = np.minimum(high, np.floor((np.maximum(p, q) + reach) / side + 1e-9).astype(int) + 1)
            if (hi <= lo).any():
                continue
            x, y, z = (np.arange(lo[k], hi[k]) * side[k] - p[k] for k in range(3))
            d = q - p
            dd = float(d @ d)
            z, y = z[:, None, None], y[:, None]
            t = np.clip((x * d[0] + y * d[1] + z * d[2]) / dd, 0, 1) if dd else 0.0
            far = (x - t * d[0]) ** 2 + (y - t * d[1]) ** 2 + (z - t * d[2]) ** 2
            i, j = lo - low, hi - low
            inside[i[2] : j[2], i[1] : j[1], i[0] : j[0]] |= far <= radius * radius * (1 + 1e-9)
        # a brush thinner than a voxel still leaves a line
        n = max(1, math.ceil(2 * float((abs(b - a) / side).max())))
        near = np.rint((a + (b - a) * np.linspace(0, 1, n + 1)[:, None]) / side).astype(int)
        near = near[((near >= low) & (near < high)).all(1)] - low
        inside[near[:, 2], near[:, 1], near[:, 0]] = True
    return tuple(slice(int(a), int(b)) for a, b in zip(low[::-1], high[::-1])), inside


def _piece(data, spacing, at):
    """The connected vessel voxels at a place, found in a box that grows until it holds them all."""
    from scipy import ndimage

    size = np.array(data.shape)
    c = np.rint(np.array(_place(at)) / spacing).astype(int)[::-1]
    if (c < 0).any() or (c >= size).any() or not data[tuple(c)] > 0:
        raise ValueError("there is no vessel at this place of the map")
    reach = 32
    while True:
        low, high = np.maximum(c - reach, 0), np.minimum(c + reach + 1, size)
        box = tuple(slice(int(a), int(b)) for a, b in zip(low, high))
        label, _ = ndimage.label(data[box] > 0, _NEAR)
        inside = label == label[tuple(c - low)]
        cut = any(
            (low[k] > 0 and inside.take(0, k).any()) or (high[k] < size[k] and inside.take(-1, k).any())
            for k in range(3)
        )
        if not cut:
            return box, inside
        reach *= 2


# ---- the graph


def add_vessel(graph, points, radius=None, *, follow=None, dark=False) -> VesselGraph:
    path, radii, joins = new_vessel(graph, points, radius, follow=follow, dark=dark)
    e = dict(do="add vessel", path=path.tolist(), radii=radii.tolist(), joins=joins)
    return change_graph(graph, e, [p if j else None for p, j in zip((points[0], points[-1]), joins)])


def remove_vessels(graph, places) -> VesselGraph:
    # a tuple is one vessel and a list holds several, but numbers with a fraction can only be a place
    if (
        _is_node(places)
        or isinstance(places, tuple)
        or any(isinstance(p, (float, np.floating)) for p in places)
    ):
        places = [places]
    places = [_link_place(graph, p) for p in places]
    return change_graph(graph, dict(do="remove vessels", at=places))


def new_vessel(graph, points, radius=None, *, follow=None, dark=False, origin=(0.0, 0.0, 0.0)):
    """Where a new vessel would run: its places, their radii, and whether its two ends are nodes of the graph.

    ``origin`` is the place of the first voxel of ``follow``.
    """
    points = list(points)
    if len(points) < 2:
        raise ValueError("a vessel needs at least two points")
    if any(map(_is_node, points[1:-1])):
        raise ValueError("only the first and the last point can be nodes of the graph")
    joins = [_is_node(points[0]), _is_node(points[-1])]
    for p in points:
        if _is_node(p) and not 0 <= p < graph.n_nodes:
            raise ValueError(f"there is no node {p}")
    if all(joins) and points[0] == points[-1]:
        raise ValueError("the vessel starts and ends at the same node")
    if radius is not None and not (math.isfinite(radius) and radius > 0):
        raise ValueError(f"the radius must be above zero; got {radius}")
    line = np.array([graph.positions[p] if _is_node(p) else _place(p) for p in points])
    measured = None
    if follow is not None:
        line, measured = trace(follow, line - origin, dark=dark)
        line = line + origin
    walked = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    length = float(walked[-1])
    if not length > 0:
        raise ValueError("the points of the vessel lie at the same place")
    step = graph.voxel or (float(np.median(graph.edge_lengths)) if graph.n_edges else 0) or length / 10
    n = min(
        max(2, round(length / step)), 100_000
    )  # a node between the ends keeps it apart from a link that is there
    at = np.linspace(0, length, n + 1)
    path = np.stack([np.interp(at, walked, line[:, k]) for k in range(3)], 1)
    path[0], path[-1] = line[0], line[-1]
    ends = [_end_radius(graph, p) if j else None for p, j in zip((points[0], points[-1]), joins)]
    usual = _usual_radii(graph, ends, at / length)
    if radius is not None:
        radii = np.full(n + 1, float(radius))
    elif measured is not None:
        radii = np.interp(at, walked, measured)
        radii = np.where(radii > 0, radii, usual)
    else:
        radii = usual
    for k, (p, j) in enumerate(zip((points[0], points[-1]), joins)):
        if j:
            radii[-k] = graph.radii[p]
    return path, radii, joins


def _end_radius(graph, node):
    """The radius at a node, and whether one vessel ends here, which the new one then continues."""
    return float(graph.radii[node]), graph.degrees[node] <= 1


def _usual_radii(graph, ends, share):
    """A radius for each place when nothing was measured, from the vessels that the new one meets.

    The end of a vessel hands on its radius. A side branch is thinner than the vessel it leaves, whose radius says little.
    """
    known = [e for e in ends if e]
    going_on = [e for e in known if e[1]]
    if len(going_on) == 2:
        return ends[0][0] + (ends[1][0] - ends[0][0]) * share
    typical = float(np.median(graph.radii)) if graph.n_nodes else 1.0
    value = going_on[0][0] if going_on else min([typical, *(e[0] for e in known)])
    return np.full(len(share), value)


def change_graph(graph, e, nodes=(None, None)) -> VesselGraph:
    """The graph with one change. ``nodes`` are the numbers of the nodes that a new vessel joins, when they are known."""
    do = e.get("do")
    if do == "add vessel":
        new, lost = _added(graph, e, nodes)
    elif do == "remove vessels":
        new, lost = _removed(graph, e)
    else:
        raise ValueError(f"a graph has no change called {do!r}")
    if lost:
        warnings.warn(
            f"{lost} source{'s' if lost > 1 else ''} or sink{'s' if lost > 1 else ''} went with this change, because no "
            "vessel ends there any more. Check the sources and sinks",
            stacklevel=3,
        )
    new.info["edits"] = [*graph.info.get("edits", []), e]
    from .flow import DirectedGraph

    if isinstance(graph, DirectedGraph) and (new.sources or new.sinks):
        start = new.info.get("levels_from")
        return new.directed(levels_from=start if start and new.info.get(start) else None)
    return new


def _added(graph, e, nodes):
    path = np.asarray(e["path"], float).reshape(-1, 3)
    radii = np.asarray(e["radii"], float).reshape(-1)
    joins = [bool(j) for j in e["joins"]]
    if len(path) < 3 or len(radii) != len(path) or len(joins) != 2:
        raise ValueError("this new vessel is not complete")
    if not (np.isfinite(path).all() and np.isfinite(radii).all() and (radii >= 0).all()):
        raise ValueError("this new vessel has a place or a radius that is not a number")
    if any(joins) and not graph.n_nodes:
        raise ValueError("the graph has no node to join")
    ends = [
        (_nearest_node(graph, path[-k]) if node is None else int(node)) if j else None
        for k, (j, node) in enumerate(zip(joins, nodes))
    ]
    if joins[0] and ends[0] == ends[1]:
        raise ValueError("the vessel starts and ends at the same node")
    own = slice(1 if joins[0] else 0, len(path) - 1 if joins[1] else len(path))
    count, first = own.stop - own.start, graph.n_nodes
    chain = [*([ends[0]] if joins[0] else []), *range(first, first + count), *([ends[1]] if joins[1] else [])]
    links = np.stack([chain[:-1], chain[1:]], 1)
    # a source or sink stays at the open end when its vessel is made longer
    info, lost = dict(graph.info), 0
    marked = {*graph.sources, *graph.sinks}
    for k in (0, 1):
        n = ends[k]
        if n in marked and graph.degrees[n] == 1:
            to = None if joins[1 - k] else (chain[-1] if k == 0 else chain[0])
            info = _moved_mark(info, n, to)
            lost += to is None
    new = VesselGraph(
        np.concatenate([graph.positions, path[own]]),
        np.concatenate([graph.radii, radii[own]]),
        np.concatenate([graph.edges, links]),
        graph.unit,
        info,
    )
    return new, lost


def _moved_mark(info, node, to):
    out = dict(info)
    for name in ("sources", "sinks"):
        if name in out:
            out[name] = sorted(to if n == node else n for n in out[name] if n != node or to is not None)
    if "openings" in out:
        out["openings"] = [
            dict(o, node=to) if o["node"] == node else o
            for o in out["openings"]
            if o["node"] != node or to is not None
        ]
    return out


def _removed(graph, e):
    from .flow import _moved

    places = np.asarray(e["at"], float).reshape(-1, 3)
    if not len(places) or not np.isfinite(places).all():
        raise ValueError("name at least one vessel to remove")
    if not graph.n_edges:
        raise ValueError("the graph has no vessel to remove")
    vessel = _vessel_of_links(graph)
    gone = np.zeros(int(vessel.max()) + 1, bool)
    gone[vessel[_nearest_links(graph, places)]] = True
    keep = ~gone[vessel]
    edges = graph.edges[keep]
    stays = np.bincount(edges.ravel(), minlength=graph.n_nodes) > 0
    stays |= graph.degrees == 0
    number = np.cumsum(stays) - 1
    lost = sum(not stays[n] for n in {*graph.sources, *graph.sinks})
    info = _moved(graph.info, stays, number)
    return VesselGraph(graph.positions[stays], graph.radii[stays], number[edges], graph.unit, info), lost


def _vessel_of_links(graph):
    from .web.measure import link_vessels

    return link_vessels(graph)[1]


def _nearest_node(graph, at):
    return int(((graph.positions - at) ** 2).sum(1).argmin())


def _nearest_links(graph, places):
    """The row of the link that is nearest to each place."""
    from scipy.spatial import cKDTree

    a, b = graph.positions[graph.edges[:, 0]], graph.positions[graph.edges[:, 1]]
    # saved places are middles of links, which a tree finds at once
    away, row = cKDTree((a + b) / 2).query(places)
    size = float(np.ptp(graph.positions, axis=0).max()) or 1.0
    d = b - a
    dd = np.maximum((d * d).sum(1), 1e-300)
    for i in np.flatnonzero(away > 1e-6 * size):
        t = np.clip(((places[i] - a) * d).sum(1) / dd, 0, 1)
        row[i] = ((a + t[:, None] * d - places[i]) ** 2).sum(1).argmin()
    return row


def link_middles(graph, vessels) -> list:
    """A place on each of these vessels, which tells it from all others: the middle of its middle link."""
    label = _vessel_of_links(graph)
    order = np.argsort(label, kind="stable")
    count = np.bincount(label)
    row = order[(np.cumsum(count) - count + count // 2)[np.asarray(vessels, int)]]
    return graph.positions[graph.edges[row]].mean(1).tolist()


def _link_place(graph, place) -> list:
    """The middle of a link of the vessel that is named by a node, by two linked nodes or by a place."""
    if _is_node(place):
        if not 0 <= place < graph.n_nodes:
            raise ValueError(f"there is no node {place}")
        if graph.degrees[place] != 2 and graph.degrees[place] != 1:
            raise ValueError(
                f"node {place} belongs to {graph.degrees[place]} vessels: name a node inside the vessel, two linked "
                "nodes, or a place near its middle"
            )
        row = np.flatnonzero((graph.edges == place).any(1))[0]
    elif np.ndim(place) == 1 and len(place) == 2 and all(map(_is_node, place)):
        row = np.flatnonzero((np.sort(graph.edges, 1) == sorted(place)).all(1))
        if not len(row):
            raise ValueError(f"nodes {place[0]} and {place[1]} are not linked")
        row = row[0]
    else:
        if not graph.n_edges:
            raise ValueError("the graph has no vessel to remove")
        row = _nearest_links(graph, np.array([_place(place)]))[0]
    return graph.positions[graph.edges[row]].mean(0).tolist()


def _is_node(p) -> bool:
    return isinstance(p, (int, np.integer)) and not isinstance(p, bool)


def _place(p) -> list:
    v = np.asarray(p, float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError(f"a place needs three numbers, x, y, z; got {p!r}")
    return v.tolist()


# ---- the path of a new vessel in the image


def trace(volume, points, *, dark: bool = False):
    """The line through these places that follows the vessel in an image or in a vessel map.

    Returns the line as places x, y, z, and the vessel radius at each, or None for an image, which does not state it.
    """
    if isinstance(volume, (str, os.PathLike)):
        volume = read_volume(volume)
    elif not isinstance(volume, Volume):
        volume = Volume(np.asarray(volume))
    points = np.asarray(points, float).reshape(-1, 3)
    parts = [_trace(volume, a, b, dark) for a, b in zip(points[:-1], points[1:])]
    line = np.concatenate([p[0][: None if k == len(parts) - 1 else -1] for k, p in enumerate(parts)])
    if parts[0][1] is None or any(r is None for _, r in parts):
        return line, None
    return line, np.concatenate([r[: None if k == len(parts) - 1 else -1] for k, (_, r) in enumerate(parts)])


def _trace(volume, a, b, dark):
    from scipy import ndimage
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    side, size = np.array(volume.spacing or (1.0, 1.0, 1.0)), np.array(volume.data.shape[::-1])
    pad = max(10 * side.min(), 0.35 * float(np.linalg.norm(b - a)))
    low = np.clip(np.floor((np.minimum(a, b) - pad) / side).astype(int), 0, size - 1)
    high = np.clip(np.ceil((np.maximum(a, b) + pad) / side).astype(int) + 1, low + 1, size)
    box = tuple(slice(int(i), int(j)) for i, j in zip(low[::-1], high[::-1]))
    # join voxels along the finest axes until the search is quick
    f = np.ones(3, int)
    while np.prod(np.ceil((high - low) / f)) > _MOST_TRACED:
        f[np.where((high - low) / f > 1, side * f, np.inf).argmin()] += 1
    raw = np.nan_to_num(np.asarray(volume.data[box]).astype("f4"))
    values = np.unique(raw[:: max(1, len(raw) // 16)])
    is_map = len(values) <= 2
    if is_map:
        inside = raw > values[0] if len(values) == 2 else raw > 0
        depth = ndimage.distance_transform_edt(np.pad(inside, 1, mode="edge"), sampling=side[::-1])[
            1:-1, 1:-1, 1:-1
        ].astype("f4")
        value = depth
    else:
        value = ndimage.gaussian_filter(raw, side.min() / side[::-1])
        if dark:
            value = -value
    value = _joined(value, f[::-1])
    lo, hi = (0.0, float(value.max())) if is_map else np.percentile(value, [20, 99.5])
    v = np.clip((value - lo) / ((hi - lo) or 1), 0, 1)
    slow = 1 / (0.03 + v**2)  # the middle of a bright vessel is the fastest way
    dims, wide = np.array(value.shape), (side * f)[::-1]
    number = np.arange(value.size).reshape(dims)
    rows, cols, cost = [], [], []
    steps = [(i, j, k) for i in (0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) > (0, 0, 0)]
    for s in steps:
        here = tuple(slice(max(0, -d), n - max(0, d)) for d, n in zip(s, dims))
        there = tuple(slice(max(0, d), n - max(0, -d)) for d, n in zip(s, dims))
        rows.append(number[here].ravel())
        cols.append(number[there].ravel())
        cost.append(((slow[here] + slow[there]) / 2 * float(np.linalg.norm(np.array(s) * wide))).ravel())
    n = value.size
    ways = coo_matrix((np.concatenate(cost), (np.concatenate(rows), np.concatenate(cols))), (n, n)).tocsr()
    middle = low * side + (f - 1) / 2 * side  # of the first joined voxel
    cell = lambda p: np.clip(np.rint((p - middle) / (side * f)).astype(int), 0, dims[::-1] - 1)
    start, end = (int(np.ravel_multi_index(cell(p)[::-1], dims)) for p in (a, b))
    _, before = dijkstra(ways, directed=False, indices=start, return_predecessors=True)
    way = [end]
    while way[-1] != start:
        way.append(int(before[way[-1]]))
    line = np.stack(np.unravel_index(way[::-1], dims), 1)[:, ::-1] * (side * f) + middle
    line = np.concatenate([[a], line[1:-1], [b]])
    for _ in range(4):  # round the corners of the voxels
        line[1:-1] = (line[:-2] + 2 * line[1:-1] + line[2:]) / 4
    if not is_map:
        return line, None
    at = np.clip(np.rint(line / side).astype(int) - low, 0, high - low - 1)
    deep = depth[at[:, 2], at[:, 1], at[:, 0]]
    return line, np.where(deep > 0, np.maximum(deep - side.min() / 2, side.min() / 2), 0)


def _joined(a, f):
    """The mean of each group of f[0] x f[1] x f[2] voxels."""
    if max(f) == 1:
        return a
    for k, n in enumerate(f):
        starts = np.arange(0, a.shape[k], n)
        many = np.diff(np.append(starts, a.shape[k]))
        a = np.add.reduceat(a, starts, axis=k) / many.reshape([-1 if j == k else 1 for j in range(3)])
    return a
