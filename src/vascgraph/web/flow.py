"""What the browser needs to show the direction of the blood and the branching levels."""

from __future__ import annotations

import csv
import io

import numpy as np

from ..flow import DirectedGraph, directed_paths
from . import measure

_ARROWS = 20000


def of_vessels(flow: DirectedGraph, link) -> dict:
    """The level, the share of the blood and the direction of each vessel between branch points.

    ``link`` is the vessel of each edge. A vessel with a source or sink in its middle gets its smallest level.
    """
    n = int(link.max()) + 1 if len(link) else 0
    level = np.full(n, np.iinfo("i4").max, "i4")
    np.minimum.at(level, link, flow.levels)
    share = np.full(n, np.nan)
    if flow.flow is not None:
        share = np.zeros(n)
        np.maximum.at(share, link, flow.flow)
    kinds = {}
    for name in ("carries", "certain"):
        kinds[name] = np.ones(n, bool)
        np.logical_and.at(kinds[name], link, getattr(flow, name))
    # the first and last node: those that no edge, or not the same number of edges, of the vessel goes on from
    begin, end = np.full(n, -1), np.full(n, -1)
    path, start, row = directed_paths(flow)
    for at, node in ((begin, path[start[:-1]]), (end, path[start[1:] - 1])):
        at[link[row]] = node
    return dict(level=level, share=share, begin=begin, end=end, **kinds)


def drawing(flow: DirectedGraph, link, scale: float) -> dict:
    """The arrays for the page, with lengths multiplied by ``scale``, and the numbers for the panel."""
    v = of_vessels(flow, link)
    why = {
        o["node"]: dict(why=o["reason"], confidence=o["confidence"]) for o in flow.info.get("openings", [])
    }
    # one arrow in the middle of each vessel: place, radius of the vessel, direction, room along the vessel
    path, start, row = directed_paths(flow)
    first, last = start[:-1], start[1:] - 1
    p = flow.positions * scale
    walked = (
        np.concatenate([[0], np.linalg.norm(np.diff(p[path], axis=0), axis=1)]) if len(path) else np.zeros(0)
    )
    walked[first] = 0
    walked = np.cumsum(walked)
    length = walked[last] - walked[first] if len(first) else np.zeros(0)
    keep = flow.levels[row] > 0
    if keep.sum() > _ARROWS:  # the longest vessels
        keep &= length >= np.sort(length[keep])[-_ARROWS]
    middle = np.searchsorted(walked, (walked[first] + length / 2)[keep]) if len(first) else np.zeros(0, int)
    middle = np.clip(middle, first[keep] + 1, last[keep])
    a, b = p[path[middle - 1]], p[path[middle]]
    way = p[path[np.minimum(middle + 1, last[keep])]] - p[path[np.maximum(middle - 2, first[keep])]]
    size = np.linalg.norm(way, axis=1, keepdims=True)
    arrows = np.zeros((int(keep.sum()), 8), "<f4")
    arrows[:, :3], arrows[:, 3] = (a + b) / 2, flow.radii[path[middle]] * scale
    arrows[:, 4:7], arrows[:, 7] = way / np.where(size > 0, size, 1), length[keep]
    certain, level = flow.certain[row[keep]], flow.levels[row[keep]]
    top = int(flow.levels.max(initial=0))
    return dict(
        levels=v["level"].astype("<u4").tobytes(),
        shares=v["share"].astype("<f4").tobytes(),
        arrows=arrows[certain].tobytes(),
        arrow_levels=level[certain].astype("<u4").tobytes(),
        estimates=arrows[~certain].tobytes(),
        estimate_levels=level[~certain].astype("<u4").tobytes(),
        info=dict(
            flow.summary(),
            levels_from=flow.info["levels_from"],
            marks=[
                dict(node=n, role=role, at=p[n].tolist(), r=float(flow.radii[n] * scale), **why.get(n, {}))
                for role, nodes in (("source", flow.sources), ("sink", flow.sinks))
                for n in nodes
            ],
            level_lengths=np.bincount(flow.levels, flow.edge_lengths, top + 1).tolist(),
        ),
    )


def vessel_table(flow: DirectedGraph, vessels: dict) -> str:
    """The table of the vessels, with the direction, level and share of the blood of each."""
    v = of_vessels(flow, vessels["link"])
    rows = list(csv.reader(io.StringIO(measure.vessel_table(flow, vessels))))
    out = io.StringIO(newline="")
    w = csv.writer(out)
    w.writerow([*rows[0], "from", "to", "level", "carries", "certain", "flow"])
    share = ["" if np.isnan(x) else f"{x:.6g}" for x in v["share"].tolist()]
    columns = (v[k].astype(int).tolist() for k in ("begin", "end", "level", "carries", "certain"))
    w.writerows([*row, *more] for row, more in zip(rows[1:], zip(*columns, share)))
    return out.getvalue()
