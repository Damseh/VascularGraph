"""The commands vascgraph check, samples, demo, batch and compare."""

from __future__ import annotations

import argparse
import sys
import warnings

from .check import check
from .compare import compare
from .graph import load
from .pipeline import FILES, process, process_folder
from .samples import SAMPLES, sample, sample_mask
from .segmentation import MODELS

_ERRORS = (OSError, ValueError, TypeError, ImportError, RuntimeError, MemoryError)


def _progress():
    if not sys.stderr.isatty():
        return None
    return lambda stage, done, total: print(
        f"\r{stage:9s}{100 * done // max(total, 1):4d}%", end="\r", file=sys.stderr, flush=True
    )


def _guard(work) -> int:
    """Run a command. Notes and errors are printed as single lines."""
    show = warnings.showwarning
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("always", UserWarning)
            warnings.showwarning = lambda message, *_, **__: print(f"note: {message}", file=sys.stderr)
            return work()
    except _ERRORS as e:
        print(f"vascgraph: {e or type(e).__name__}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nvascgraph: stopped", file=sys.stderr)
        return 130
    finally:
        warnings.showwarning = show


def _check(argv) -> int:
    p = argparse.ArgumentParser(prog="vascgraph check", description="Test the installation in a few seconds.")
    p.add_argument("--segment", action="store_true", help="also segment a raw scan; downloads a model once")
    p.add_argument("--model", choices=list(MODELS), default="vesselfm", help="model for --segment")
    a = p.parse_args(argv)
    return _guard(lambda: 0 if check(a.segment, a.model) else 1)


def _samples(argv) -> int:
    p = argparse.ArgumentParser(prog="vascgraph samples", description="List the sample scans.")
    p.parse_args(argv)
    for name, s in SAMPLES.items():
        kind = "raw image" if s.raw else "vessel map"
        where = f"downloaded, {s.megabytes} MB" if s.url else "included"
        print(f"{name:16s}{s.title}\n{'':16s}{kind}, {where}, {s.licence}\n{'':16s}{s.source}")
    print("\nTry one: vascgraph demo two-photon-map results")
    return 0


def _demo(argv) -> int:
    p = argparse.ArgumentParser(
        prog="vascgraph demo",
        description="Turn a sample scan into a graph and save it. Raw ones are segmented first.",
    )
    p.add_argument(
        "sample", nargs="?", default="two-photon-map", choices=list(SAMPLES), help="default: two-photon-map"
    )
    p.add_argument(
        "folder", nargs="?", default="vascgraph-demo", help="for the results (default: vascgraph-demo)"
    )
    p.add_argument(
        "--model", choices=list(MODELS), help="for the raw samples (default: the one that suits the sample)"
    )
    p.add_argument("--view", action="store_true", help="then show the scan and the graph in the browser")
    a = p.parse_args(argv)

    def work():
        s = SAMPLES[a.sample]
        model = a.model or s.model
        progress = _progress()
        scan = sample(a.sample, progress)
        print(f"{scan}\n{s.source}, {s.licence}", flush=True)
        if s.raw:
            print(
                f"finding the vessels with {MODELS[model].title}, licence: {MODELS[model].licence}",
                flush=True,
            )
        mask = sample_mask(a.sample)
        options = dict(s.segment_options) if model == s.model else {}
        if mask:
            print("using a mask to leave out the scalp and the skull", flush=True)
            options.update(mask=mask, mask_grow=0 if s.brain else 3)
        try:
            result = process(
                scan, a.folder, segment=model if s.raw else None, save=("npz", "csv", "vessels", "vtp", "glb", "map"),
                segment_options=options if s.raw else None, extract_options=s.extract_options, progress=progress,
            )  # fmt: skip
        except ImportError as e:
            raise ImportError(f"{e}\nWithout it, try: vascgraph demo two-photon-map") from e
        print(f"{result.graph}\nin {result.seconds:.1f} s. Files:")
        for path in result.files:
            print(f"  {path}")
        if a.view:
            from .web import view

            window = view(result.volume, result.graph)
            print(f"VascGraph is open at {window.address}\nPress Ctrl+C here to close it.", flush=True)
            try:
                import threading

                threading.Event().wait()
            except KeyboardInterrupt:
                print()
            finally:
                window.close()
        return 0

    return _guard(work)


def _batch(argv) -> int:
    from .__main__ import _choice, _scales, _three

    p = argparse.ArgumentParser(
        prog="vascgraph batch",
        description="Turn many scans into graphs, with the same settings, and write summary.csv. "
        "Scans that are finished are skipped when it is started again.",
    )
    p.add_argument("scans", nargs="+", help="one folder of scans, or several scans")
    p.add_argument("--out", required=True, metavar="FOLDER", help="folder for the results")
    p.add_argument(
        "--segment", choices=list(MODELS), help="the scans are raw images: segment them with this model"
    )
    p.add_argument("--dark", action="store_true", help="vessels are darker than their surroundings")
    p.add_argument("--scales", type=_scales, metavar="LIST",
                   help="resolutions to segment at; 1,0.5 helps with wide vessels (default 1)")  # fmt: skip
    p.add_argument("--probability", type=float, help="lower finds more vessels (default 0.5)")
    p.add_argument(
        "--spacing", type=_three(float, "the voxel size"), metavar="X,Y,Z", help="voxel size of all scans"
    )
    p.add_argument("--unit", help="name of the length unit")
    p.add_argument("--channel", type=_choice, help="channel to read, as a number from 0 or a name")
    p.add_argument(
        "--margin", type=int, default=16, help="at least the largest vessel radius in voxels (default 16)"
    )
    p.add_argument(
        "--largest-part", action="store_true", help="keep only the largest connected part of each graph"
    )
    p.add_argument("--node-spacing", type=float, metavar="N", help="nodes at equal distances, N voxels apart")
    p.add_argument("--save", default="npz,csv,vessels,map", metavar="LIST",
                   help=f"files for each scan, from {','.join(FILES)} (default: npz,csv,vessels,map)")  # fmt: skip
    p.add_argument("--overwrite", action="store_true", help="run finished scans again")
    a = p.parse_args(argv)
    if (a.dark or a.probability is not None or a.scales) and not a.segment:
        p.error("--dark, --probability and --scales need --segment")
    chosen = dict(vessels="dark" if a.dark else None, threshold=a.probability, scales=a.scales)
    chosen = {k: v for k, v in chosen.items() if v is not None}

    # named only when it is on, so that results from before this option still count as finished
    after = dict(largest_part=True) if a.largest_part else {}

    def report(row):
        if row["status"] == "failed":
            print(f"{row['name']}: FAILED. {row['error']}", flush=True)
        else:
            print(f"{row['name']}: {row['status']}, {row['junctions']} junctions, "
                  f"length {row['total_length']:.4g} {row['unit']}", flush=True)  # fmt: skip

    def work():
        rows = process_folder(
            a.scans[0] if len(a.scans) == 1 else a.scans, a.out, overwrite=a.overwrite, save=a.save.split(","),
            report=report, segment=a.segment, spacing=a.spacing, unit=a.unit, node_spacing=a.node_spacing,
            read_options=None if a.channel is None else dict(channel=a.channel), segment_options=chosen or None,
            extract_options=dict(margin=a.margin), progress=_progress(), **after,
        )  # fmt: skip
        failed = sum(r["status"] == "failed" for r in rows)
        print(f"{len(rows) - failed} of {len(rows)} scans are done. Table: {a.out}/summary.csv")
        return 1 if failed else 0

    return _guard(work)


def _compare(argv) -> int:
    p = argparse.ArgumentParser(
        prog="vascgraph compare", description="Score a graph against a known one of the same volume."
    )
    p.add_argument("graph", help="a .npz, .json or .swc file")
    p.add_argument("truth", help="the known graph, in one of the same formats")
    p.add_argument("--tolerance", type=float, metavar="D",
                   help="largest distance at which two places count as the same, in the unit of the graphs "
                   "(default: the known vessel radius, and at least 2 voxels)")  # fmt: skip
    a = p.parse_args(argv)

    def work():
        for name, value in compare(load(a.graph), load(a.truth), tolerance=a.tolerance).items():
            print(f"{name:20s}{value:.4g}")
        return 0

    return _guard(work)


COMMANDS = {"check": _check, "samples": _samples, "demo": _demo, "batch": _batch, "compare": _compare}
