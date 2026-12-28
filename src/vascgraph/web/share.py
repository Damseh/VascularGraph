"""Results as one web page that opens in any browser, without VascGraph and without a connection.

The page is the interface itself. In place of the local server it carries the data, made small enough to send.
"""

from __future__ import annotations

import base64
import gzip
import html
import json
import re
from pathlib import Path

import numpy as np

from .. import __version__
from ..readers.base import Volume
from . import measure
from .pyramid import Pyramid

_STATIC = Path(__file__).parent / "static"
_IMAGE = 8_000_000  # most voxels of a raw image in the page; it hardly gets smaller when packed
_MAP = 30_000_000  # and of a vessel map, which packs well
_TRIANGLES = 1_500_000
_DETAIL = (0.8, 1.2, 1.8)


def method(session) -> str:
    """How the graph was made, in words and as Python code, so that others can repeat it."""
    g, source = session.graph, session.source or {}
    info = g.info
    unit = {"voxel": "voxels"}.get(g.unit, g.unit)
    out = [
        f"Made with VascGraph {__version__}",
        f"File: {info.get('source') or source.get('name', 'unknown')}",
    ]
    if source.get("size"):
        out.append(f"Size: {' x '.join(map(str, source['size']))} voxels (x, y, z)")
        out.append(f"Voxel size: {' x '.join(f'{v:.7g}' for v in source['spacing'])} {unit}")
    how = info.get("segmentation")
    code = ["import vascgraph"]
    if session.graph_file:
        out.append(f"Graph file: {session.graph_file}")
        code.append(f"graph = vascgraph.load({session.graph_file!r})")
    elif source.get("size") and info.get("spacing"):
        size = f"spacing={tuple(float(v) for v in source['spacing'])}, unit={g.unit!r}"
        read = "".join(f", {k}={v!r}" for k, v in (source.get("read") or {}).items())
        code.append(f"volume = vascgraph.read_volume({source['name']!r}{read})")
        mask = info.get("mask")
        if mask:
            out.append(f"Only what is inside this mask: {mask['name']}, grown by {mask['grow']:g} {unit}")
            read = "".join(f", {k}={v!r}" for k, v in (mask.get("read") or {}).items())
            code.append(f"mask = vascgraph.read_volume({mask['name']!r}{read})")
            code.append(f"inside = vascgraph.read_mask(mask, volume, grow={mask['grow']:g}, "
                        f"spacing={tuple(float(v) for v in source['spacing'])})")  # fmt: skip
        if info.get("crop"):
            crop = [tuple(int(v) for v in c) for c in info["crop"]]
            out.append("Part used: " + ", ".join(f"{a} {lo} to {hi}" for a, (lo, hi) in zip("xyz", crop)))
            code.append("part = volume.data[" + ", ".join(f"{lo}:{hi}" for lo, hi in crop[::-1]) + "]")
            if mask:
                code.append("inside = inside[" + ", ".join(f"{lo}:{hi}" for lo, hi in crop[::-1]) + "]")
        name = "part" if info.get("crop") else "volume"
        if mask:
            size += ", mask=inside"
        by_hand = info.get("map_edits")
        if by_hand and by_hand["how"] != "segment":
            how = None
        if how:
            out.append(
                f"Vessels found with: {how['model']}, vessels {how['vessels']}, probability above {how['threshold']:g}"
            )
            code.append(f"vessels = vascgraph.segment({name}, {size}, model={how['model']!r}, vessels={how['vessels']!r}, "
                        f"threshold={how['threshold']:g}, scales={tuple(how['scales'])})")  # fmt: skip
            if by_hand:
                _map_by_hand(session, by_hand, name, out, code)
            code.append("graph = vascgraph.extract(vessels)")
        elif by_hand:
            _map_by_hand(session, by_hand, name, out, code)
            spacing = tuple(float(v) for v in source["spacing"])
            code.append(f"graph = vascgraph.extract(vessels, spacing={spacing}, unit={g.unit!r})")
        else:
            more = "".join(f", {k}={v!r}" for k, v in (info.get("options") or {}).items())
            code.append(f"graph = vascgraph.extract({name}, {size}{more})")
    changes = session.edits()["graph"]
    if changes:
        added = sum(e["do"] == "add vessel" for e in changes)
        gone = sum(len(e["at"]) for e in changes if e["do"] == "remove vessels")
        out.append(f"Changed by hand: vessels added: {added}, vessels removed: {gone}")
        code.append(f"graph = vascgraph.edit(graph, {session.stem + '_edits.json'!r})")
    kept = info.get("largest_part")
    if kept:
        out.append(
            f"Only the largest of {kept['parts']} connected parts, with {kept['length_share']:.1%} of the length"
        )
        code.append("graph = graph.largest_part()")
    if info.get("node_spacing"):
        step = info["node_spacing"]
        if info.get("spacing"):
            out.append(f"Nodes: {step / min(info['spacing']):.3g} voxels apart along each vessel")
        else:
            out.append(f"Nodes: {step:.3g} {unit} apart along each vessel")
        code.append(f"graph = graph.resample({float(step):.6g}, voxels=False)")
    if session.flow:
        f = session.flow
        for name, nodes in (
            ("Sources, where blood enters", f.sources),
            ("Sinks, where blood leaves", f.sinks),
        ):
            if nodes:
                out.append(f"{name}: node {', '.join(map(str, nodes))}")
        start = f.info["levels_from"]
        out.append(f"Branching levels count from the {start}")
        usual = "sources" if f.sources else "sinks"
        more = "" if start == usual else f", levels_from={start!r}"
        code.append(f"graph = graph.directed(sources={f.sources}, sinks={f.sinks}{more})")
    out.append("The vessels are drawn with smooth walls. All numbers come from the graph itself.")
    text = "\n".join(out)
    return text + ("\n\nThe same in Python:\n\n" + "\n".join(code) + "\n" if len(code) > 1 else "\n")


def _map_by_hand(session, start, name, out, code):
    """What was done to the vessel map by hand, in words and as code."""
    many = lambda do: sum(e["do"] == do for e in start["edits"])
    word = dict(segment="the vessels that were found", copy="the vessel map", empty="an empty vessel map",
                file=start.get("name"))[start["how"]]  # fmt: skip
    pieces = many("remove piece")
    out.append(
        f"Vessel map: {word}, changed by hand. Strokes that add: {many('paint')}, strokes that erase: {many('erase')}, "
        f"pieces removed: {pieces}"
    )
    limit = f" > {start['threshold']:g}" if start.get("threshold") else ""
    if start["how"] == "file":
        read = "".join(f", {k}={v!r}" for k, v in (start.get("read") or {}).items())
        code.append(f"vessels = vascgraph.read_volume({start['name']!r}{read}).data{limit}")
    elif start["how"] == "empty":
        code.append("vessels = 0 * volume.data")
    elif start["how"] == "copy":
        code.append(f"vessels = volume.data{limit}")
    if start["how"] != "segment":  # the brush needs the voxel size
        spacing = tuple(float(v) for v in session.source["spacing"])
        code.append(f"vessels = vascgraph.Volume(vessels, {spacing}, {session.source['unit']!r})")
    if start["edits"]:
        code.append(f"vessels = vascgraph.edit(vessels, {session.stem + '_edits.json'!r})")
    if name == "part" and start["how"] != "segment":
        crop = session.graph.info["crop"]
        cut = ", ".join(f"{int(lo)}:{int(hi)}" for lo, hi in crop[::-1])
        code.append(f"vessels = vessels.data[{cut}]")


def _part(session, name):
    """The volume of a layer where the graph is, as (volume, spacing, origin)."""
    layer = session.layers[name][1]
    crop = session.graph.info.get("crop")
    if name != "raw" or not crop or any(layer.origin):
        return layer, None
    return layer, tuple((int(a), int(b)) for a, b in crop)


def _small(session, name, most):
    """The layer at the finest resolution with at most this many voxels, as its description and levels."""
    layer, crop = _part(session, name)
    pyramid, spacing, origin = layer.pyramid, layer.spacing, layer.origin
    if crop:
        (x0, x1), (y0, y1), (z0, z1) = crop
        how = dict(low=pyramid.low, high=pyramid.high, threshold=pyramid.threshold)
        pyramid = Pyramid(
            Volume(layer.volume.data[z0:z1, y0:y1, x0:x1]).data, spacing, folder=session.folder, **how
        )
        origin = tuple(a * s for a, s in zip((x0, y0, z0), spacing))
    level = next(
        (i for i, d in enumerate(pyramid.dims) if np.prod(d, dtype=float) <= most), len(pyramid.dims) - 1
    )
    base = pyramid.factors[level]
    k = session.scale()
    about = pyramid.describe()
    for key in ("dims", "grids", "maxima"):
        about[key] = about[key][level:]
    about["factors"] = [[a // b for a, b in zip(f, base[::-1])] for f in about["factors"][level:]]
    about["side"] = [s * f * k for s, f in zip(spacing, base[::-1])]
    # a coarser voxel starts where its first fine voxel starts
    about["origin"] = [(o + (f - 1) / 2 * s) * k for o, f, s in zip(origin, base[::-1], spacing)]
    about["reduced"] = max(base)
    whole = (slice(None),) * 3
    return about, [np.ascontiguousarray(pyramid._read(i, whole)) for i in range(level, len(pyramid.dims))]


def page(session, title: str = "", notes: str = "", image: bool = True) -> bytes:
    """The page. ``title`` and ``notes`` are shown on it, and without ``image`` the raw image stays out."""
    with session._lock:
        if session.graph is None:
            raise ValueError("there is no graph to share")
        drawing, about, graph, flow = session.drawing, dict(session.about), session.graph, session.flow
        names = [n for n in session.layers if image or session.layers[n][1].pyramid.threshold is not None]
        layers = {n: _small(session, n, _MAP if session.layers[n][1].pyramid.threshold is not None else _IMAGE)
                  for n in names}  # fmt: skip
        source = dict(session.source)
    data: dict[str, bytes] = {}
    ids = {}
    for i, (name, (text, levels)) in enumerate(layers.items(), 1):
        ids[name] = i
        data[f"layer/{i}"] = json.dumps(text).encode()
        for k, a in enumerate(levels):
            data[f"level/{i}/{k}"] = a.tobytes()
    for k, v in drawing.items():
        if isinstance(v, bytes):
            data[f"graph/{k}"] = v
    if flow:
        for k, v in session.flow_drawing.items():
            data[f"flow/{k}"] = json.dumps(v).encode() if k == "info" else v
    many = 2 * _TRIANGLES
    for detail in _DETAIL:
        # try a few tiles first, because all of them may be far too many
        some = range(0, len(drawing["tiles"]), max(1, len(drawing["tiles"]) // 40))
        guess = (
            sum(_triangles(measure.tile_mesh(drawing, t, detail)) for t in some)
            * len(drawing["tiles"])
            / len(some)
        )
        if guess > 1.3 * _TRIANGLES:
            continue
        meshes = [measure.tile_mesh(drawing, t, detail) for t in range(len(drawing["tiles"]))]
        many = sum(map(_triangles, meshes))
        if many <= 1.3 * _TRIANGLES:
            data.update({f"mesh/{t}": m for t, m in enumerate(meshes) if _triangles(m)})
            break
    data["export/vessels"] = session.export("vessels")[1]
    if graph.n_nodes < 300_000:
        data["export/csv"] = session.export("csv")[1]
    state = dict(busy=None, error=None, notes=[], choice=None, source=source, layers=ids, graph=1,
                 flow=2 if flow else None, proposal=None)  # fmt: skip
    shown = dict(
        title=title.strip() or source["name"], notes=notes.strip(), method=method(session), version=__version__,
        stem=session.stem, exports=[k[7:] for k in data if k.startswith("export/")],
    )  # fmt: skip
    for k, v in dict(
        state=state, about=dict(version=__version__, models=[], torch=False), info=about, shared=shown
    ).items():
        data[k] = json.dumps(v, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)).encode()

    text = (_STATIC / "index.html").read_text(encoding="utf-8")
    style = (_STATIC / "style.css").read_text(encoding="utf-8")
    text = text.replace('<link rel="stylesheet" href="static/style.css">', f"<style>{style}</style>")
    icon = base64.b64encode((_STATIC / "icon.svg").read_bytes()).decode()
    text = text.replace("static/icon.svg", f"data:image/svg+xml;base64,{icon}")
    text = text.replace("<title>VascGraph</title>", f"<title>{html.escape(shown['title'])}</title>")
    text = text.replace("<body>", '<body class="shared">')
    text = text.replace("Open a volume to begin", "Opening the result")
    packed = "\n".join(
        f'<script type="text/plain" data-name="{k}">{base64.b64encode(gzip.compress(v, 6)).decode()}</script>'
        for k, v in data.items()
    )
    notice = (
        "<!-- three.js, "
        + (_STATIC / "vendor" / "LICENSE-three.txt").read_text(encoding="utf-8").strip()
        + " -->"
    )
    start = '<script type="module" src="static/app.js"></script>'
    if start not in text:
        raise RuntimeError("the page has no place for its program")
    return text.replace(
        start, f'{notice}\n{packed}\n<script type="module">\n{_program()}\n</script>'
    ).encode()


def _triangles(mesh: bytes) -> int:
    return int.from_bytes(mesh[4:8], "little")


def _program() -> str:
    """The modules of the page as one program. Each becomes a function, so that their names cannot clash."""
    files = {
        "core": "vendor/three.core.min.js", "three": "vendor/three.module.min.js", "scene": "scene.js",
        "slices": "slices.js", "shared": "shared.js", "edit": "edit.js", "app": "app.js",
    }  # fmt: skip
    found = {Path(f).name: k for k, f in files.items()}
    out = []
    for name, file in files.items():
        code = (_STATIC / file).read_text(encoding="utf-8")
        code = re.sub(r"(?m)^//# sourceMappingURL.*$", "", code)
        gives = []

        def names(text, colon):
            return ",".join(
                re.sub(r"\s+as\s+", colon, part.strip()) for part in text.split(",") if part.strip()
            )

        def take(m):
            what, module = m[1].strip(), found[Path(m[2]).name]
            if what.startswith("*"):
                return f"const {what.split()[-1]}=_modules.{module};"
            return f"const {{{names(what[1:-1], ':')}}}=_modules.{module};"

        def pass_on(m, gives=gives):
            for part in m[1].split(","):
                a, _, b = part.strip().partition(" as ")
                gives.append(f"{b or a}:_modules.{found[Path(m[2]).name]}.{a}")
            return ""

        def give(m, gives=gives):
            for part in m[1].split(","):
                a, _, b = part.strip().partition(" as ")
                gives.append(f"{b or a}:{a}")
            return ""

        path = r"[\"'](\.[^\"']+)[\"'];?"
        code = re.sub(r"\bimport\s*(\{[^}]*\}|\*\s*as\s+\w+)\s*from\s*" + path, take, code)
        code = re.sub(r"\bexport\s*\{([^}]*)\}\s*from\s*" + path, pass_on, code)
        code = re.sub(r"\bexport\s*\{([^}]*)\};?", give, code)
        for m in re.finditer(r"(?m)^export (?:class|const|function|async function) (\w+)", code):
            gives.append(f"{m[1]}:{m[1]}")
        code = re.sub(r"(?m)^export (?=class|const|function|async)", "", code)
        out.append(f"_modules.{name}=await(async()=>{{\n{code}\nreturn{{{','.join(gives)}}}}})();")
    return "const _modules={};\n" + "\n".join(out).replace("</script", "<\\/script")
