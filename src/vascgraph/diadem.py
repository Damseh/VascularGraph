"""The DIADEM score, from the original program."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path

import numpy as np

from .graph import VesselGraph


def _write_tree(graph, root, path, scale):
    """The part of the graph around ``root`` as an SWC tree. Each loop loses its longest link.

    Each link gets a node in the middle: the program stops when a vessel has none between its two ends.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import breadth_first_order, minimum_spanning_tree

    links = graph.to_scipy()
    links.data = np.maximum(links.data, 1e-12)  # two nodes at one place are still linked
    tree = minimum_spanning_tree(csr_matrix(links))
    order, parent = breadth_first_order(tree, root, directed=False)
    row = np.zeros(graph.n_nodes, int)
    row[order] = 2 * np.arange(len(order)) + 1
    places = graph.positions * scale
    with open(path, "w", encoding="ascii") as f:
        for n in order.tolist():
            x, y, z = places[n]
            up = -1
            if n != root:
                up = row[n] - 1
                a, b, c = (places[n] + places[parent[n]]) / 2
                f.write(f"{up} 2 {a:.8g} {b:.8g} {c:.8g} 1 {row[parent[n]]}\n")
            f.write(f"{row[n]} 2 {x:.8g} {y:.8g} {z:.8g} 1 {up}\n")
    inside = np.zeros(graph.n_nodes, bool)
    inside[order] = True
    kept = inside[graph.edges[:, 0]]
    return float(graph.edge_lengths[kept].sum() / graph.total_length), int(kept.sum()) - len(order) + 1


def diadem(
    graph: VesselGraph, truth: VesselGraph, *, root=None, tolerance: float | None = None, program=None
) -> float:
    """The DIADEM score of a vessel tree against a known one: 1 is the best, 0 the worst.

    It asks for each branch point and end of ``truth`` whether ``graph`` has it at the same place and at the same
    path length from its ancestors. Points with more vessels behind them count more.

    The score is for trees. Of each graph, only the connected part at ``root`` counts, and its loops are opened
    with a minimum spanning tree, as in the VascGraph paper. A warning tells when that leaves anything out. Use
    :func:`compare` for networks with loops.

    It is computed by the original program of Gillette et al. (2011), which needs Java and is not part of this
    package. ``DiademMetric.jar`` and ``JSAP-2.1.jar`` are in ``legacy/VascGraph/GraphValidation`` of the VascGraph
    repository. Keep both in one folder.

    Parameters
    ----------
    root
        x, y, z of the place where the tree starts, in the unit of the graphs. Default: the thickest vessel end of
        ``truth``.
    tolerance
        Largest distance, in the unit of the graphs, at which two points count as the same. Default: the mean
        vessel radius of ``truth``, and at least 2 voxels.
    program
        Path of ``DiademMetric.jar``. Default: the environment variable ``VASCGRAPH_DIADEM``.
    """
    if graph.unit != truth.unit:
        raise ValueError(f"the graphs have different length units: {graph.unit} and {truth.unit}")
    if not graph.total_length or not truth.total_length:
        raise ValueError("both graphs need vessels with a length above zero")
    program = program or os.environ.get("VASCGRAPH_DIADEM")
    if not program:
        raise ValueError("give the path of DiademMetric.jar as program, or in VASCGRAPH_DIADEM")
    program = Path(program).resolve()
    for file in (program, program.with_name("JSAP-2.1.jar")):
        if not file.is_file():
            raise FileNotFoundError(f"{file} does not exist")
    java = shutil.which("java")
    if java is None:
        raise RuntimeError("the DIADEM program needs Java, which was not found")
    voxel = graph.voxel or truth.voxel or (1.0 if truth.unit == "voxel" else None)
    if tolerance is None:
        if voxel is None:
            raise ValueError("the voxel size of these graphs is not known: give a tolerance")
        middle = truth.radii[truth.edges].mean(1)
        tolerance = max(2 * voxel, float(np.average(middle, weights=truth.edge_lengths)))
    elif not tolerance > 0:
        raise ValueError(f"tolerance must be above zero; got {tolerance}")
    if root is None:
        ends = truth.ends
        if not len(ends):
            raise ValueError("no vessel of truth has an end to start from: give a root")
        root = truth.positions[ends[truth.radii[ends].argmax()]]
    root = np.asarray(root, float)
    if root.shape != (3,):
        raise ValueError("root must be x, y, z")

    # the program has fixed distances in it that were meant for voxels, so it always gets voxels
    scale = 1 / voxel if voxel else 2 / tolerance
    with tempfile.TemporaryDirectory(prefix="vascgraph-diadem-") as folder:
        files = []
        for name, g in (("truth", truth), ("graph", graph)):
            files.append(Path(folder) / f"{name}.swc")
            linked = np.flatnonzero(g.degrees > 0)
            start = linked[np.linalg.norm(g.positions[linked] - root, axis=1).argmin()]
            share, loops = _write_tree(g, int(start), files[-1], scale)
            if loops or share < 0.999:
                warnings.warn(
                    f"DIADEM scores trees: {share:.0%} of the length of {name} is in the part at the root, "
                    f"and {loops} loops were opened",
                    stacklevel=2,
                )
        reach = f"{tolerance * scale:.8g}"
        command = [java, "-Xss256m", "-jar", str(program), "-G", str(files[0]), "-T", str(files[1])]
        command += ["-x", reach, "-z", reach, "-R", "1", "--z-path", "true"]
        command += ["--xyPathThresh", "0.08", "--zPathThresh", "0.2"]  # the defaults in its manual
        done = subprocess.run(command, capture_output=True, text=True, check=False)
    score = re.search(r"^Score:\s*([\d.]+)\s*$", done.stdout, re.M)
    if not score:
        said = (done.stdout + done.stderr).strip().splitlines()
        raise RuntimeError(f"the DIADEM program gave no score: {said[-1] if said else 'it said nothing'}")
    return float(score[1])
