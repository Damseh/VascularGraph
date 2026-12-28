"""A quick test of the installation."""

from __future__ import annotations

import os
import platform
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np


def check(segment: bool = False, model: str = "vesselfm", *, quiet: bool = False) -> bool:
    """Try each part of VascGraph on small data with a known answer, and say what works.

    It takes a few seconds and downloads nothing. ``segment=True`` also finds the vessels in a raw scan with
    ``model``, which downloads its weights on first use and can take a minute without a graphics card.

    Returns True when everything that was tried works. Without PyTorch, only segmentation is missing: that is
    said, and does not count as a failure unless ``segment=True``.
    """
    from . import __version__, compare, extract, load, read_volume, sample, save_volume, synthetic_vessels
    from ._engine import core
    from .io import Volume

    say = (lambda *_: None) if quiet else (lambda text: print(text, flush=True))
    good = True

    def attempt(name, work):
        nonlocal good
        start = time.perf_counter()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                said = work()
        except Exception as e:  # noqa: BLE001 - every kind of failure is reported
            good = False
            say(f"  FAILED  {name}: {type(e).__name__}: {e}")
            return
        say(f"  ok      {name}: {said} ({time.perf_counter() - start:.1f} s)")

    def expect(truth, text):
        if not truth:
            raise RuntimeError(text)

    volume, truth = synthetic_vessels()
    made = []

    def graph_of_tree():
        graph = extract(volume, spacing=(1, 1, 1), unit="um")
        truth.unit = "um"
        score = compare(graph, truth)
        expect(
            len(graph.junctions) == 4 and graph.n_loops == 1, f"4 junctions and 1 loop expected, got {graph}"
        )
        expect(score["f1"] > 0.95, f"the centrelines agree for {score['f1']:.0%} only")
        made.append(graph)
        return f"4 junctions and 1 loop found, {score['f1']:.0%} of the centreline right"

    def files():
        expect(made, "there is no graph to save")
        with tempfile.TemporaryDirectory(prefix="vascgraph-check-") as folder:
            path = save_volume(Volume(volume.astype(np.uint8), (1, 1, 1), "um"), Path(folder) / "map.nii.gz")
            back = read_volume(path)
            same = np.array_equal(back.data, volume)
            del back  # Windows deletes no file that is open
            expect(same, "a saved volume was not the same when read back")
            for name in ("g.npz", "g.json"):
                g = load(made[0].save(Path(folder) / name)[0])
                expect(
                    np.array_equal(g.positions, made[0].positions), f"{name} was not the same when read back"
                )
        return "saved and read back"

    def real():
        whole = sample("two-photon-map")
        part = Volume(np.ascontiguousarray(whole.data[:, :150, 150:]), whole.spacing, whole.unit)
        graph = extract(part)
        expect(len(graph.junctions) > 5, f"far fewer branch points than expected: {graph}")
        return f"{len(graph.junctions)} junctions in a block of mouse brain"

    def walls():
        expect(made, "there is no graph to draw")
        mesh = made[0].surface()
        expect(len(mesh.triangles) > 100, "the surface is empty")
        return f"{len(mesh.triangles)} triangles"

    say(
        f"VascGraph {__version__}, Python {platform.python_version()}, {platform.system()} {platform.machine()}, "
        f"{core.max_threads()} threads"
    )
    if core.max_threads() == 1 and (os.cpu_count() or 1) > 1 and "OMP_NUM_THREADS" not in os.environ:
        say("  note    only one processor core is used, because it was built without OpenMP")
    attempt("graph of a drawn vessel tree", graph_of_tree)
    attempt("files", files)
    attempt("graph of a real vessel map", real)
    attempt("smooth surface", walls)

    torch = None
    try:
        import torch

        mps = getattr(torch.backends, "mps", None)
        device = (
            "NVIDIA card"
            if torch.cuda.is_available()
            else "Apple graphics"
            if mps and mps.is_available()
            else "processor"
        )
        say(f"  ok      PyTorch {torch.__version__}, runs on the {device}")
    except Exception as e:  # noqa: BLE001 - a broken PyTorch raises many kinds of errors
        missing = isinstance(e, ModuleNotFoundError) and e.name == "torch"
        why = "PyTorch is not installed" if missing else f"PyTorch does not start ({e})"
        say(
            f"  {'note  ' if missing else 'FAILED'}  {why}, so raw images cannot be segmented. Vessel maps work"
        )
        good = good and missing
    if segment:
        attempt(f"vessels in a raw MR angiogram, with {model}", lambda: _segmented(model, expect))
    elif torch:
        say("  note    segmentation was not tried. vascgraph check --segment does that")
    say("Everything that was tried works." if good else "Something does not work. See the lines with FAILED.")
    return good


def _segmented(model, expect):
    from . import extract, sample, segment

    vessels = segment(sample("mra"), model=model)
    share = float(vessels.data.mean())
    graph = extract(vessels)
    expect(
        0.005 < share < 0.2 and len(graph.junctions) > 5,
        f"an unlikely result: {share:.1%} is vessel, {graph}",
    )
    return f"{share:.1%} of the volume is vessel, {len(graph.junctions)} junctions"
