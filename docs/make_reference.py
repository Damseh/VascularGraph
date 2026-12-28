"""Write docs/python.md from the docstrings of the installed package: python docs/make_reference.py"""

import inspect
import re
from dataclasses import fields, is_dataclass
from pathlib import Path

import vascgraph
from vascgraph.web import Window

GROUPS = {
    "Read and write volumes": ["read_volume", "Volume", "save_volume", "supported_formats", "ChoiceNeeded"],
    "All steps in one call": ["process", "process_folder", "Result"],
    "Find the vessels": ["segment", "MODELS", "download_weights", "read_mask", "apply_mask"],
    "Change them by hand": ["paint", "remove_piece", "edit"],
    "Make the graph": ["extract", "Settings"],
    "The graph": ["VesselGraph", "load", "compare", "diadem"],
    "Blood flow": ["suggest_openings", "Opening", "ask_ai", "Proposal", "DirectedGraph"],
    "Surfaces": ["SurfaceMesh"],
    "The browser interface": ["view"],
    "Try it out": ["check", "sample", "sample_mask", "SAMPLES", "synthetic_vessels"],
}
HEAD = """---
title: Python
parent: Reference
nav_order: 1
---

<!-- Made by docs/make_reference.py from the docstrings. Change those, not this file. -->

# Python

Everything here is in the package itself: `import vascgraph`, then `vascgraph.extract(...)`. The [guides](guides.md) show how the
parts work together.
"""


def markdown(text):
    """From the marks used in docstrings to those of Markdown."""
    text = re.sub(r":\w+:`~?\.?([^`]+)`", lambda m: f"`{m[1].removeprefix('vascgraph.')}`", text)
    return text.replace("``", "`")


def bullets(text):
    """Lines of a name, some spaces and a meaning, as a list."""
    text = re.sub(r"^(`\.?\w+`) {2,}(.*)$", r"- \1: \2", text, flags=re.M)
    return re.sub(r"\.\n- ", ".\n\n- ", text)


def body(thing):
    """The docstring, with its list of parameters as a table."""
    text = markdown(inspect.getdoc(thing) or "")
    text, _, rest = text.partition("\nParameters\n----------\n")
    rest, _, returned = rest.partition("\nReturns\n-------\n")
    text = bullets(text)
    if not rest:
        return text.strip()
    rows = []
    for line in rest.splitlines():
        if line and not line.startswith(" "):
            rows.append([line, ""])
        elif rows:
            rows[-1][1] += " " + line.strip()
    names = lambda row: ", ".join(f"`{n.strip()}`" for n in row[0].split(","))
    table = ["| Parameter | Meaning |", "|---|---|"]
    table += [f"| {names(r)} | {r[1].strip().replace('|', chr(92) + '|')} |" for r in rows]
    end = ["", "**Returns:** " + bullets(returned).strip()] if returned else []
    return "\n".join([text.strip(), "", *table, *end])


def signature(name, thing):
    s = inspect.signature(thing)
    parts = [p for p in s.parameters.values() if p.name != "self" and not p.name.startswith("_")]
    text, star = [], False
    for p in parts:
        if p.kind is p.KEYWORD_ONLY and not star:
            text, star = [*text, "*"], True
        if p.kind is p.VAR_KEYWORD:
            text.append(f"**{p.name}")
            continue
        text.append(p.name if p.default is p.empty else f"{p.name}={default(p.default)}")
    line = f"{name}({', '.join(text)})"
    if len(line) > 100:
        line = f"{name}(\n    " + ",\n    ".join(text) + ",\n)"
    return f"```python\n{line}\n```"


def default(value):
    return "..." if type(value).__name__ == "_HAS_DEFAULT_FACTORY_CLASS" else repr(value)


def members(cls):
    out = []
    data = {f.name for f in fields(cls)} if is_dataclass(cls) else set()
    for name, thing in vars(cls).items():
        if name.startswith("_") or name in data:
            continue
        if isinstance(thing, property) or type(thing).__name__ == "cached_property":
            text = inspect.getdoc(thing.fget if isinstance(thing, property) else thing.func)
            out.append((0, f"| `{name}` | {markdown(' '.join((text or WORDS[name]).split()))} |"))
        elif callable(thing) or isinstance(thing, (classmethod, staticmethod)):
            made = getattr(cls, name)
            out.append((1, f"### {cls.__name__}.{name}\n\n{signature(name, made)}\n\n{body(made)}"))
    table = [t for k, t in out if k == 0]
    if table:
        table = ["| Property | Meaning |\n|---|---|\n" + "\n".join(table)]
    return "\n\n".join([*table, *(t for k, t in out if k == 1)])


# properties whose name says it all, so that they have no docstring
WORDS = {
    "n_nodes": "Number of nodes",
    "n_edges": "Number of edges",
    "edge_lengths": "Length of each edge",
    "total_length": "Length of all vessels together",
    "n_parts": "Number of connected parts",
    "volume": "Volume inside the mesh",
    "area": "Area of the mesh",
}


def entry(name):
    thing = getattr(vascgraph, name)
    if name == "MODELS":
        rows = "\n".join(f"| `{k}` | {m.title} | {m.megabytes} MB | {m.licence} |" for k, m in thing.items())
        return (
            "## MODELS\n\nThe segmentation models, by name. Each one has `title`, `licence`, `citation`, `url` and "
            f"`megabytes`.\n\n| Name | Model | Download | Licence |\n|---|---|---|---|\n{rows}"
        )
    if name == "SAMPLES":
        return (
            "## SAMPLES\n\nThe sample scans, by name. Each one has `title`, `raw` (True for an image that must be segmented), "
            "`source`, `licence`, and `segment_options` and `extract_options`, the settings of `segment` and `extract` that suit it. "
            f"[Samples and quick test](samples.md) describes them: {', '.join(f'`{k}`' for k in thing)}."
        )
    parts = [f"## {name}", signature(name, thing), body(thing)]
    if name == "Settings":
        source = inspect.getsource(thing)
        rows = re.findall(r"^    (\w+): \w+ = (\S+)  #: (.*)$", source, re.M)
        parts.append("| Setting | Default | Meaning |\n|---|---|---|\n"
                     + "\n".join(f"| `{a}` | {float(b):g} | {c[0].upper() + c[1:]} |" for a, b, c in rows))  # fmt: skip
    elif name == "Result":
        parts.append(
            "| Property | Meaning |\n|---|---|\n| `volume` | The scan as it was read |\n| `vessels` | The vessel map, or the "
            "scan itself when it was one already |\n| `graph` | The `VesselGraph` |\n| `files` | Paths of the saved files |\n"
            "| `seconds` | The run time |"
        )
    elif name == "view":
        parts.append("It returns a window, with these:\n\n" + members(Window))
    elif inspect.isclass(thing):
        parts.append(members(thing))
    return "\n\n".join(p for p in parts if p)


def main():
    listed = [n for names in GROUPS.values() for n in names]
    if missing := set(vascgraph.__all__) ^ set(listed):
        raise SystemExit(f"GROUPS and vascgraph.__all__ differ: {', '.join(sorted(missing))}")
    index = "\n".join(
        f"- **{g}:** " + ", ".join(f"[`{n}`](#{n.lower()})" for n in names) for g, names in GROUPS.items()
    )
    text = "\n\n".join([HEAD.rstrip(), index, *(entry(n) for n in listed)]) + "\n"
    Path(__file__).with_name("python.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
