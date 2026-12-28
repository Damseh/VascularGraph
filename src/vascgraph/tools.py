"""The commands vascgraph check, samples, demo, batch, compare and flow."""

from __future__ import annotations

import argparse
import sys
import warnings
from dataclasses import asdict

from .assistant import ask_ai
from .check import check
from .compare import compare
from .graph import load
from .openings import VESSELS, _end_radii, suggest_openings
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


def _nodes(text):
    out = [t.strip() for t in text.split(",") if t.strip()]
    if not out or not all(t.isdecimal() or (t[:4] == "tree" and t[4:].isdecimal()) for t in out):
        raise argparse.ArgumentTypeError("expected node numbers such as 12,57, or a tree such as tree1")
    return out


def _flow(argv):
    p = argparse.ArgumentParser(
        prog="vascgraph flow",
        description="Set where blood enters (sources) and leaves (sinks) a graph, and save the directed graph. The "
        "output can be the input of the next run: its sources and sinks stay until you change them.",
        epilog="They are applied in this order: --remove, --suggest or --ask-ai, --source and --sink, --others. "
        "NODES are node numbers such as 12,57, or tree1 for all ends of that tree of wide vessels.",
    )
    p.add_argument("graph", help="a graph that vascgraph made: .npz, .json or .csv")
    p.add_argument("output", nargs="?", help="directed graph: .npz, .json, .csv, .graphml, .vtp or .swc. "
                   "Without it, the sources and sinks are only listed")  # fmt: skip
    p.add_argument("--ends", action="store_true", help="list all vessel ends, the widest first, and stop")
    p.add_argument("--vessels", choices=VESSELS, default="both", help="what the scan shows (default both)")
    how = p.add_mutually_exclusive_group()
    how.add_argument(
        "--suggest", action="store_true", help="suggest sources and sinks from the vessel widths"
    )
    how.add_argument("--ask-ai", action="store_true",
                     help="ask an AI model; sends measurements of the graph to Anthropic, and needs your own paid "
                     "key in ANTHROPIC_API_KEY")  # fmt: skip
    p.add_argument("--about", default="", metavar="TEXT", help="what the AI should know about the scan")
    p.add_argument(
        "--source", type=_nodes, action="extend", default=[], metavar="NODES", help="blood enters here"
    )
    p.add_argument(
        "--sink", type=_nodes, action="extend", default=[], metavar="NODES", help="blood leaves here"
    )
    p.add_argument("--remove", type=lambda t: t if t == "all" else _nodes(t), metavar="NODES",
                   help="these are no source or sink; all removes every one")  # fmt: skip
    p.add_argument("--others", choices=("source", "sink"), help="the role of all other vessel ends")
    p.add_argument("--levels-from", choices=("sources", "sinks"), help="where the branching levels start")
    p.add_argument(
        "--largest-part",
        action="store_true",
        help="keep only the largest connected part; the node numbers are then those of that part",
    )
    p.add_argument("--all", action="store_true", help="print every line of a long list")
    p.add_argument("--quiet", action="store_true", help="print nothing but errors")
    a = p.parse_args(argv)
    if a.output and not a.output.lower().endswith((".csv", ".npz", ".json", ".graphml", ".vtp", ".swc")):
        p.error("the output must end in .csv, .npz, .json, .graphml, .vtp or .swc")
    if a.about and not a.ask_ai:
        p.error("--about needs --ask-ai")
    if a.ends and a.output:
        p.error("--ends only lists, so it takes no output")

    def work():
        graph = load(a.graph)
        if a.largest_part:
            graph = graph.largest_part()
        ends, width = _end_radii(graph)
        radius = dict(zip(ends.tolist(), width.tolist()))
        wide = suggest_openings(graph, "both")
        tree = {o.node: o.tree for o in wide}

        def pick(names):
            out = []
            for t in names or []:
                if t.isdecimal():
                    if int(t) >= graph.n_nodes:
                        raise ValueError(f"there is no node {t}")
                    out.append(int(t))
                else:
                    own = [n for n, k in tree.items() if k == int(t[4:])]
                    if not own:
                        raise ValueError(f"there is no {t}; see --ends")
                    out += own
            return out

        def table(rows):
            unit = {"voxel": "voxels"}.get(graph.unit, graph.unit)
            print(f"{'node':>8}  {'role':9}  {'radius':>8}  {'x, y, z in ' + unit:28}  {'tree':>4}  why")
            shown = rows if a.all else rows[:25]
            for n, role, why in shown:
                r = radius.get(n, graph.radii[n])
                at = ", ".join(f"{v:.1f}" for v in graph.positions[n])
                print(f"{n:8d}  {role:9}  {r:8.3g}  {at:28}  {tree.get(n, ''):>4}  {why}")
            if len(rows) > len(shown):
                print(f"and {len(rows) - len(shown)} more; --all prints them")

        was = {o["node"]: o for o in graph.info.get("openings", [])}
        marks = {}
        for role, nodes in (("source", graph.sources), ("sink", graph.sinks)):
            for n in nodes:
                marks[n] = {"reason": "", "confidence": None, **was.get(n, {}), "node": n, "role": role}
        if a.ends:
            role = lambda n: marks[n]["role"] if n in marks else ""
            table([(n, role(n), "") for n in sorted(radius, key=lambda n: (-radius[n], n))])
            return 0

        gone = set(marks) if a.remove == "all" else set(pick(a.remove))
        for n in gone:
            marks.pop(n, None)
        if a.remove == "all":
            gone = set()
        found, summary, start = [], "", None
        if a.suggest:
            found = [asdict(o) for o in suggest_openings(graph, a.vessels)]
        if a.ask_ai:
            step = lambda n: a.quiet or print(f"asking the AI, step {n}", file=sys.stderr)
            answer = ask_ai(graph, a.vessels, a.about, progress=step)
            found, summary = answer.notes, answer.summary
        for o in found:
            if o["node"] not in gone:
                marks[o["node"]] = {k: o[k] for k in ("node", "role", "reason", "confidence")}
        chosen = {}
        for role, names in (("source", a.source), ("sink", a.sink)):
            for n in pick(names):
                if chosen.setdefault(n, role) != role:
                    raise ValueError(f"node {n} cannot be a source and a sink")
                marks[n] = dict(node=n, role=role, reason="set by hand", confidence=None)
        if a.others:
            for n in ends.tolist():
                if n not in gone and not marks.get(n, {}).get("role"):
                    marks[n] = dict(node=n, role=a.others, reason="set with all other ends", confidence=None)

        of = lambda role: [n for n, o in marks.items() if o["role"] == role]
        sources, sinks, open_ = of("source"), of("sink"), of(None)
        if not a.quiet:
            if summary:
                print(f"The AI says: {summary}\n")
            rows = []
            for group, word in ((sources, "source"), (sinks, "sink"), (open_, "undecided")):
                for n in sorted(group, key=lambda n: (-radius.get(n, graph.radii[n]), n)):
                    o = marks[n]
                    sure = f" ({o['confidence']} confidence)" if o["confidence"] and o["role"] else ""
                    rows.append((n, word, o["reason"] + sure))
            if rows:
                table(rows)
            print(
                f"{len(sources)} sources, {len(sinks)} sinks" + (f", {len(open_)} undecided" if open_ else "")
            )
            if open_:
                print(
                    "The shape does not tell arteries from veins. Give the undecided ends a role with --source and --sink."
                )
        if not a.output:
            if not a.quiet:
                print("Nothing was saved. Name an output file to make the directed graph.")
            return 0
        if not sources and not sinks:
            raise ValueError("there is no source or sink yet: use --suggest, --ask-ai, --source or --sink")
        start = a.levels_from or graph.info.get("levels_from")
        if not a.levels_from and not (sources if start == "sources" else sinks):
            start = None
        flow = graph.directed(sources, sinks, levels_from=start, notes=list(marks.values()))
        files = flow.save(a.output)
        if not a.quiet:
            print(f"{flow}\nwrote {', '.join(map(str, files))}")
        return 0

    return _guard(work)


COMMANDS = {
    "flow": _flow,
    "check": _check,
    "samples": _samples,
    "demo": _demo,
    "batch": _batch,
    "compare": _compare,
}
