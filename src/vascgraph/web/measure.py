"""Measurements and drawing data of a graph, fast enough for millions of links."""

from __future__ import annotations

import csv
import io

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .. import surface
from .._engine import core
from ..graph import VesselGraph

_TILES = 6000  # at most this many pieces are drawn


def _pairs(graph):
    """The two links at each node that has exactly two, as (nodes, first link, second link)."""
    m = graph.n_edges
    node = graph.edges.T.ravel()
    link = np.tile(np.arange(m), 2)
    order = np.argsort(node, kind="stable")
    first = np.concatenate([[0], np.cumsum(graph.degrees)])[:-1]
    two = np.flatnonzero(graph.degrees == 2)
    return two, link[order[first[two]]], link[order[first[two] + 1]]


def link_vessels(graph: VesselGraph) -> tuple[int, np.ndarray]:
    """The number of vessels between branch points, and the vessel of each link."""
    m = graph.n_edges
    _, a, b = _pairs(graph)
    return connected_components(coo_matrix((np.ones(len(a), "i1"), (a, b)), (m, m)), directed=False)


def vessels(graph: VesselGraph) -> dict:
    """Measurements of each vessel between branch points, and the vessel of each link.

    The numbers are those of :meth:`VesselGraph.vessels`, without the order of the nodes.
    """
    m = graph.n_edges
    if not m:
        zero = np.zeros(0)
        return dict(
            link=np.zeros(0, "u4"), length=zero, radius=zero, volume=zero, tortuosity=zero, links=zero
        )
    n, label = link_vessels(graph)
    d = graph.edge_lengths
    r0, r1 = graph.radii[graph.edges[:, 0]], graph.radii[graph.edges[:, 1]]
    length = np.bincount(label, d, n)
    links = np.bincount(label, minlength=n)
    with np.errstate(divide="ignore", invalid="ignore"):
        radius = np.bincount(label, (r0 + r1) / 2 * d, n) / length
        radius = np.where(length > 0, radius, np.bincount(label, (r0 + r1) / 2, n) / links)
    volume = np.bincount(label, np.pi / 3 * d * (r0 * r0 + r0 * r1 + r1 * r1), n)
    # the ends of a vessel are its nodes that are not in the middle of it; a closed loop has none
    node, owner = graph.edges.T.ravel(), np.tile(label, 2)
    end = graph.degrees[node] != 2
    node, owner = node[end], owner[end]
    order = np.argsort(owner, kind="stable")
    node, owner = node[order], owner[order]
    straight = np.zeros(n)
    same = np.flatnonzero(owner[1:] == owner[:-1])
    p = graph.positions
    straight[owner[same]] = np.linalg.norm(p[node[same]] - p[node[same + 1]], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        tortuosity = np.where(straight > 0, length / straight, np.inf)
    return dict(
        link=label.astype("u4"),
        length=length,
        radius=radius,
        volume=volume,
        tortuosity=tortuosity,
        links=links,
    )


def vessel_table(graph: VesselGraph, v: dict) -> str:
    u = graph.unit
    out = io.StringIO(newline="")
    w = csv.writer(out)
    w.writerow(["vessel", f"length_{u}", f"mean_radius_{u}", f"volume_{u}3", "tortuosity", "links"])
    for i, row in enumerate(
        zip(*(v[k].tolist() for k in ("length", "radius", "volume", "tortuosity", "links")))
    ):
        w.writerow([i, *(f"{x:.6g}" for x in row[:4]), int(row[4])])
    return out.getvalue()


def parts(graph: VesselGraph) -> np.ndarray:
    """Number of the connected part of each node, the part with the greatest vessel length first."""
    n = graph.n_nodes
    e = graph.edges
    k, label = connected_components(
        coo_matrix((np.ones(len(e), "i1"), (e[:, 0], e[:, 1])), (n, n)), directed=False
    )
    rank = np.empty(k, int)
    rank[np.argsort(-np.bincount(label[e[:, 0]], graph.edge_lengths, k), kind="stable")] = np.arange(k)
    return rank[label]


def simplify(edges, positions, vessel, limit, rounds=6):
    """Fewer, longer links for a view from far away. Branch points, ends and vessels stay."""
    n = len(positions)
    rng = np.random.default_rng(0)
    for _ in range(rounds):
        degree = np.bincount(edges.ravel(), minlength=n)
        node, link = edges.T.ravel(), np.tile(np.arange(len(edges)), 2)
        order = np.argsort(node, kind="stable")
        first = np.concatenate([[0], np.cumsum(degree)])[:-1]
        two = np.flatnonzero(degree == 2)
        a, b = link[order[first[two]]], link[order[first[two] + 1]]
        p, q = edges[a].sum(1) - two, edges[b].sum(1) - two  # the nodes at the other ends
        ok = (p != q) & (np.linalg.norm(positions[p] - positions[q], axis=1) < limit)
        # drop nodes that are not neighbours of each other in the same round
        rank = np.zeros(n)
        rank[two[ok]] = rng.random(int(ok.sum())) + 1e-9
        ok &= (rank[two] > rank[p]) & (rank[two] > rank[q])
        if not ok.any():
            break
        keep = np.ones(len(edges), bool)
        keep[b[ok]] = False
        edges = edges.copy()
        edges[a[ok]] = np.stack([p[ok], q[ok]], 1)
        edges, vessel = edges[keep], vessel[keep]
    return edges, vessel


def _pack(p, r, edges, vessel, part):
    a, b = edges[:, 0], edges[:, 1]
    links = np.empty((len(edges), 8), "<f4")
    links[:, :3], links[:, 3], links[:, 4:7], links[:, 7] = p[a], r[a], p[b], r[b]
    return links, np.stack([vessel, part[vessel]], 1).astype("<u4")


def _tile_keys(at):
    at = np.asarray(at, np.int64) + (1 << 19)
    return at[:, 0] << 40 | at[:, 1] << 20 | at[:, 2]


def _in_tiles(p, r, edges, vessel, part, keys, side):
    """Links sorted by the tile that holds their middle, once in full and once simplified.

    Each row of the list says where the links of a tile are: start, count, start and count in the simplified
    list, the box around them (6 numbers), the mean length of a link and the widest radius.
    """
    few_edges, few_vessel = simplify(edges, p, vessel, limit=12.0)
    packed, cuts = [], []
    for e, v in ((edges, vessel), (few_edges, few_vessel)):
        middle = (p[e[:, 0]] + p[e[:, 1]]) / 2
        tile = np.searchsorted(keys, _tile_keys(np.floor(middle / side)))
        order = np.argsort(tile, kind="stable")
        packed.append(_pack(p, r, e[order], v[order], part))
        cuts.append(np.searchsorted(tile[order], np.arange(len(keys) + 1)))
    (links, ids), (few, few_ids) = packed
    rows = []
    for k in range(len(keys)):
        i, j = cuts[0][k : k + 2].tolist()
        a, b = cuts[1][k : k + 2].tolist()
        s = np.concatenate([links[i:j], few[a:b]])
        if not len(s):
            rows.append([i, 0, a, 0, 0, 0, 0, 0, 0, 0, 0, 0])
            continue
        w = float(s[:, [3, 7]].max())
        box = np.concatenate([s[:, :3], s[:, 4:7]])
        full = links[i:j] if j > i else s
        step = float(np.linalg.norm(full[:, :3] - full[:, 4:7], axis=1).mean())
        rows.append([i, j - i, a, b - a, *(box.min(0) - w).tolist(), *(box.max(0) + w).tolist(), step, w])
    return rows, links, ids, few, few_ids


def drawing(graph: VesselGraph, v: dict, scale: float, smooth: float = 1.0) -> dict:
    """Everything the browser needs to draw the graph, with lengths multiplied by ``scale``.

    The space is cut into tiles, so that the browser can skip a tile, draw it simply, or ask for its surface.
    """
    p, r = graph.positions * scale, graph.radii * scale
    node_part = parts(graph)
    part = np.zeros(len(v["length"]), "u4")
    part[v["link"]] = node_part[graph.edges[:, 0]]
    shape = surface.make(graph, v["link"], 1 / scale, smooth)
    side = 1
    while True:
        tiles, widest = shape.tiles(side)
        if len(tiles) <= _TILES:
            break
        side *= 2
    length = side * core.SURFACE_CELL
    line = shape.lines()
    q, start = line["points"], line["starts"]
    ahead = np.ones(len(q), bool)
    ahead[start[1:] - 1] = False
    first = np.flatnonzero(ahead)
    sets = {
        "smooth": (q, line["radii"], np.stack([first, first + 1], 1), line["vessel"][first].astype("u4")),
        "exact": (p, r, graph.edges, v["link"]),
    }
    places = [np.floor((s[0][s[2][:, 0]] + s[0][s[2][:, 1]]) / 2 / length).astype(int) for s in sets.values()]
    at = np.concatenate([tiles, *places])
    keys, one, same = np.unique(_tile_keys(at), return_index=True, return_inverse=True)
    wide = np.zeros(len(keys))
    np.maximum.at(wide, same.reshape(-1)[: len(tiles)], widest)
    out = {}
    blocks = {}
    for name, (points, radii, edges, vessel) in sets.items():
        rows, *arrays = _in_tiles(points, radii, edges, vessel, part, keys, length)
        blocks[name] = rows
        for k, a in zip(("fine", "fine_ids", "coarse", "coarse_ids"), arrays):
            out[f"{name}_{k}"] = a.tobytes()
    marks = dict(junctions=graph.junctions, ends=graph.ends, nodes=np.arange(graph.n_nodes))
    for name, nodes in marks.items():
        out[name] = np.concatenate([p[nodes], r[nodes, None]], 1).astype("<f4").tobytes()
    out["vessels"] = (
        np.stack([v[k] for k in ("length", "radius", "volume", "tortuosity")], 1).astype("<f4").tobytes()
    )
    ends = np.full(graph.n_nodes, 0, "<u4")
    ends[graph.edges] = v["link"][:, None]
    out["end_nodes"] = np.stack([graph.ends, ends[graph.ends]], 1).astype("<u4").tobytes()
    out["parts"] = part.astype("<u4").tobytes()
    out["info"] = dict(blocks=blocks, tiles=at[one].tolist(), widest=wide.tolist(), tile_side=length)
    out["shape"], out["tiles"], out["cells"] = shape, at[one].tolist(), side
    return out


def tile_mesh(drawing: dict, tile: int, detail: float) -> bytes:
    """The surface in one tile: numbers of points and triangles, corner and size of its box, then the data.

    A point takes 16 bytes: place and radius as shares of the box size (4 x 16 bits), normal (4 x 8 bits) and
    vessel (32 bits). A triangle is three point numbers of 32 bits.
    """
    side = drawing["cells"]
    low = [v * side for v in drawing["tiles"][tile]]
    m = drawing["shape"].mesh(low, [v + side for v in low], detail)
    p, t = m["points"], m["triangles"]
    if not len(t):
        return np.zeros(2, "<u4").tobytes() + np.zeros(4, "<f4").tobytes()
    corner = p.min(0)
    size = max(float((p.max(0) - corner).max()), float(m["radii"].max()), 1e-6)
    rows = np.empty(len(p), [("p", "<u2", 3), ("r", "<u2"), ("n", "i1", 4), ("v", "<u4")])
    rows["p"] = np.rint((p - corner) / size * 65535)
    rows["r"] = np.rint(m["radii"] / size * 65535)
    rows["n"], rows["v"] = m["normals"], m["vessel"]
    head = np.array([len(p), len(t)], "<u4").tobytes() + np.array([*corner, size], "<f4").tobytes()
    return head + rows.tobytes() + t.astype("<u4").tobytes()


def histogram(values, weights, bins=24) -> dict:
    if not len(values):
        return dict(edges=[], counts=[])
    top = float(np.percentile(values, 99.5)) or 1.0
    counts, edges = np.histogram(np.minimum(values, top), bins, (0, top), weights=weights)
    return dict(edges=edges.tolist(), counts=counts.tolist())
