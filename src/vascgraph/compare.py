"""How well a graph agrees with a known one."""

from __future__ import annotations

import numpy as np

from .graph import VesselGraph


def _along(graph, step):
    """Points on the links at most ``step`` apart, with the radius there and the length each stands for."""
    n = np.maximum(1, np.ceil(graph.edge_lengths / step)).astype(int)
    k = np.repeat(np.arange(len(n)), n)
    t = (np.arange(len(k)) - np.repeat(np.cumsum(n) - n, n) + 0.5) / n[k]
    a, b = graph.edges[k].T
    points = graph.positions[a] * (1 - t[:, None]) + graph.positions[b] * t[:, None]
    return points, graph.radii[a] * (1 - t) + graph.radii[b] * t, (graph.edge_lengths / n)[k]


def compare(graph: VesselGraph, truth: VesselGraph, *, tolerance: float | None = None) -> dict:
    """Compare a graph with a known one of the same volume, such as one made from a hand-drawn vessel map.

    Parameters
    ----------
    tolerance
        Largest distance, in the unit of the graphs, at which two places count as the same. Default: the vessel
        radius in ``truth`` at that place, and at least 2 voxels.

    Returns
    -------
    A dict. All shares are between 0 and 1.

    ``precision``           share of the length of ``graph`` that lies on a vessel of ``truth``
    ``recall``              share of the length of ``truth`` that ``graph`` found
    ``f1``                  the two in one number
    ``distance``            mean distance between the centrelines, where they agree
    ``radius_error``        mean difference of the radii there, as a share of the true radius (nan without radii)
    ``junction_precision``  share of the branch points of ``graph`` that are in ``truth``
    ``junction_recall``     share of the branch points of ``truth`` that ``graph`` found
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

    p, r, w = _along(graph, step)
    q, s, v = _along(truth, step)
    there, back = cKDTree(q), cKDTree(p)
    d, i = there.query(p)
    right = d <= np.maximum(least, share * s[i])
    e, _ = back.query(q)
    found = e <= np.maximum(least, share * s)
    precision, recall = float(w[right].sum() / w.sum()), float(v[found].sum() / v.sum())
    known = right & (s[i] > 0)

    a, b = graph.junctions, truth.junctions
    pairs = 0
    if len(a) and len(b):
        reach = np.maximum(least, share * truth.radii[b])
        near = cKDTree(graph.positions[a]).query_ball_point(truth.positions[b], reach)
        many = [len(x) for x in near]
        col, row = np.concatenate([*near, []]).astype(int), np.repeat(np.arange(len(b)), many)
        links = coo_matrix((np.ones(len(col), "i1"), (row, col)), (len(b), len(a))).tocsr()
        pairs = int((maximum_bipartite_matching(links) >= 0).sum())  # each branch point counts once
    return dict(
        precision=precision,
        recall=recall,
        f1=2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        distance=float(np.average(d[right], weights=w[right])) if right.any() else float("nan"),
        radius_error=float(np.average(abs(r - s[i])[known] / s[i][known], weights=w[known])) if known.any() else float("nan"),
        junction_precision=pairs / len(a) if len(a) else float("nan"),
        junction_recall=pairs / len(b) if len(b) else float("nan"),
    )  # fmt: skip
