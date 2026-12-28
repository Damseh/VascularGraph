"""Asks an AI model for the likely sources and sinks. It runs only when the user asks for it.

The model is sent measurements of the graph and what the user wrote about the scan. It is not sent the image, the name
of the file or anything else. Its answer is a proposal, which the user checks.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

try:
    from typing_extensions import TypedDict  # the AI package brings it, and needs this one before Python 3.12
except ImportError:
    from typing import TypedDict

from .flow import marked_paths
from .openings import VESSELS, _at_border, _end_radii, suggest_openings

MODEL = "claude-opus-5-6"
_PAGE = 100  # vessel ends in one answer
_TURNS = 16
_KINDS = {
    "arteries": "arteries, for example MR or CT angiography",
    "veins": "veins, for example venography",
    "both": "arteries, capillaries and veins together, for example microscopy",
}
_TASK = """\
You help a researcher prepare a graph of blood vessels for a blood flow simulation. The graph was traced from a 3D scan. \
Decide at which vessel ends blood enters the graph (sources) and at which it leaves (sinks). There can be several of each. \
The researcher checks your proposal on a 3D view before it is used.

Work from the measurements that the tools give and from what the researcher says about the scan: the organ, the species, the \
modality, and which way x, y and z point. Useful signs are vessel radius, whether a vessel is cut off by the border of the \
scan (it goes on outside) or stops inside it (often a gap in the tracing), how the radius changes from the end inwards, \
and which ends belong to one tree of wide vessels, because the ends of one arterial tree are not a mix of arteries and veins.

A vessel tree looks the same whether it is an artery or a vein, so with both in one scan the roles often cannot be told \
from the shape. Say so, give those openings low confidence, and name what would settle it, such as the known flow direction \
in one surface vessel. Do not present a guess as knowledge.

Check a proposal with try_directions before you give it. Then call propose once, with every source and every sink that \
matters. When all remaining ends are plain outlets or inlets, set the rest instead of listing them. Write reasons for a \
biologist: one short sentence each, without node numbers."""


Rest = Literal["source", "sink", "neither"]


class Mark(TypedDict):
    node: int
    role: Literal["source", "sink"]
    confidence: Literal["high", "medium", "low"]
    reason: str


@dataclass(frozen=True)
class Proposal:
    """Sources and sinks that an AI model proposes, as :func:`ask_ai` gives them."""

    sources: list[int]  #: nodes where blood enters
    sinks: list[int]  #: nodes where blood leaves
    notes: list[dict] = field(repr=False)  #: ``node``, ``role``, ``reason`` and ``confidence`` of each
    summary: str  #: what the model says about its proposal, and how sure it is
    tokens: int  #: how much text the request took, which sets its price


def ask_ai(graph, vessels: str = "both", about: str = "", key: str | None = None, progress=None) -> Proposal:
    """Ask an AI model for the likely sources and sinks. Check its proposal before you use it.

    This sends positions, radii and lengths of vessels, and what you write in ``about``, to Anthropic. It does not send
    the image or the name of the file. It needs your own API key, and each request is paid from your account. It also
    needs one more package: ``pip install "anthropic>=2.2"``.

    >>> found = vascgraph.ask_ai(graph, "both", "mouse cortex, z = 0 is the brain surface")
    >>> print(found.summary)
    >>> flow = graph.directed(found.sources, found.sinks, notes=found.notes)

    Parameters
    ----------
    graph
        The vessel graph.
    vessels
        What the scan shows: ``"arteries"``, ``"veins"`` or ``"both"``.
    about
        What you know about the scan: organ, species, method, and which way x, y and z point.
    key
        The API key. Default: the one in the environment variable ``ANTHROPIC_API_KEY``.
    progress
        Called with the number of each step.
    """
    if vessels not in VESSELS:
        raise ValueError(f"vessels must be one of {', '.join(VESSELS)}; got {vessels!r}")
    if not key and not key_is_set():
        raise ValueError("this needs your key for the AI service: set ANTHROPIC_API_KEY")
    found = ask(graph, vessels, about, key, progress or (lambda turn: None))
    notes = {o["node"]: o for o in found["openings"]}
    if found["rest"] != "neither":
        for n in graph.ends.tolist():
            notes.setdefault(
                n,
                dict(node=n, role=found["rest"], reason="set with all other ends by the AI", confidence=None),
            )
    of = lambda role: [n for n, o in notes.items() if o["role"] == role]
    return Proposal(of("source"), of("sink"), list(notes.values()), found["summary"], found["tokens"])


def available() -> bool:
    from importlib.util import find_spec

    return find_spec("anthropic") is not None


def key_is_set() -> bool:
    """Whether this computer already holds a key in the place where the AI service looks for it."""
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


class Tools:
    """What the model may ask about the graph, and where its proposal arrives."""

    def __init__(self, graph):
        self.graph = graph
        self.proposal = None
        self.path, self.start = marked_paths(graph, [])
        self.near = {}
        for k, (s, e) in enumerate(zip(self.start[:-1].tolist(), self.start[1:].tolist())):
            for node in {int(self.path[s]), int(self.path[e - 1])}:
                self.near.setdefault(node, []).append(k)
        self.ends = _end_table(graph, self.path, self.start)

    def overview(self) -> dict:
        g = self.graph
        low, high = g.positions.min(0), g.positions.max(0)
        r = g.radii[g.edges].mean(1)
        order = np.argsort(r)
        along = np.cumsum(g.edge_lengths[order])
        at = [float(r[order][np.searchsorted(along, along[-1] * q)]) for q in (0.05, 0.5, 0.95)]
        return dict(
            g.summary(),
            box_from=_short(low),
            box_to=_short(high),
            radius_by_length=dict(zip(("5%", "50%", "95%"), _short(at))),
        )

    def vessel_ends(self, first: int) -> str:
        rows = self.ends[max(0, first) : max(0, first) + _PAGE]
        return json.dumps(dict(ends=len(self.ends), first=max(0, first), rows=rows))

    def follow(self, node: int, vessels: int) -> str:
        """From a node along the widest vessel, branch point after branch point."""
        if node not in self.near:
            raise ValueError(f"node {node} is not a vessel end or a branch point")
        out, came = [], None
        for _ in range(min(max(1, vessels), 30)):
            ways = [k for k in self.near[node] if k != came]
            if not ways:
                break
            widest = max(ways, key=self._radius)
            way = self._way(widest, node)
            g = self.graph
            out.append(
                dict(
                    from_node=node,
                    to_node=int(way[-1]),
                    length=_short(np.linalg.norm(np.diff(g.positions[way], axis=0), axis=1).sum()),
                    radius_along=_short(g.radii[way[np.linspace(0, len(way) - 1, 5).astype(int)]]),
                    to=_short(g.positions[way[-1]]),
                    other_branches=[
                        dict(radius=_short(self._radius(k)), to_node=int(self._way(k, node)[-1]))
                        for k in ways
                        if k != widest
                    ],
                )
            )
            node, came = int(way[-1]), widest
        return json.dumps(out)

    def try_directions(self, sources: list[int], sinks: list[int], rest: str) -> str:
        sources, sinks = self._with_rest(sources, sinks, rest)
        flow = self.graph.directed(sources, sinks)
        s = flow.summary()
        out = {k: s[k] for k in ("levels", "reached_share", "carries_share", "certain_share")}
        if flow.flow is not None:
            part = np.zeros(self.graph.n_nodes)
            np.add.at(part, flow.edges[:, 0], flow.flow)
            np.add.at(part, flow.edges[:, 1], flow.flow)  # an end has one edge, so this is what passes there
            out["share_of_blood_at_sources"] = {int(n): _short(part[n]) for n in flow.sources[:50]}
            top = sorted(flow.sinks, key=lambda n: -part[n])[:20]
            out["share_of_blood_at_the_main_sinks"] = {int(n): _short(part[n]) for n in top}
        return json.dumps(_short(out))

    def propose(self, openings: list, rest: str, summary: str) -> str:
        given = {}
        for o in openings:
            self._end(o["node"])
            if given.get(o["node"], o)["role"] != o["role"]:
                raise ValueError(f"node {o['node']} is given both roles")
            given[o["node"]] = dict(o)
        self._with_rest(
            [n for n, o in given.items() if o["role"] == "source"],
            [n for n, o in given.items() if o["role"] == "sink"],
            rest,
        )
        self.proposal = dict(openings=list(given.values()), rest=rest, summary=str(summary))
        return "The researcher sees the proposal now. End with one short sentence."

    def _end(self, node):
        if not 0 <= node < self.graph.n_nodes or self.graph.degrees[node] != 1:
            raise ValueError(f"node {node} is not a vessel end")
        return node

    def _with_rest(self, sources, sinks, rest):
        for n in [*sources, *sinks]:
            self._end(n)
        if rest != "neither":
            others = [int(n) for n in self.graph.ends if n not in {*sources, *sinks}]
            sources, sinks = (
                ([*sources, *others], sinks) if rest == "source" else (sources, [*sinks, *others])
            )
        if not sources and not sinks:
            raise ValueError("give at least one source or sink")
        return sources, sinks

    def _way(self, k, node):
        way = self.path[self.start[k] : self.start[k + 1]]
        return way if way[0] == node else way[::-1]

    def _radius(self, k):
        return float(self.graph.radii[self.path[self.start[k] : self.start[k + 1]]].mean())


def _end_table(graph, path, start):
    """What the model learns about each vessel end, the widest first."""
    nodes, radius = _end_radii(graph)
    border = _at_border(graph, nodes, radius)
    tree = {o.node: o.tree for o in suggest_openings(graph, "both")}
    way = {}
    for s, e in zip(start[:-1].tolist(), start[1:].tolist()):
        way[int(path[s])], way[int(path[e - 1])] = path[s:e], path[s:e][::-1]
    p, rows = graph.positions, []
    for i in np.argsort(-radius, kind="stable").tolist():
        node = int(nodes[i])
        steps = np.linalg.norm(np.diff(p[way[node]], axis=0), axis=1)
        out = p[node] - p[way[node][min(5, len(way[node]) - 1)]]
        row = dict(
            node=node,
            radius=radius[i],
            at=p[node],
            points_out_along=out / (np.linalg.norm(out) or 1.0),
            cut_off_by_border=bool(border[i]),
            vessel_length=steps.sum(),
            mean_radius=graph.radii[way[node]].mean(),
            part=int(graph.parts[node]),
        )
        if node in tree:
            row["tree_of_wide_vessels"] = tree[node]
        rows.append(_short(row))
    return rows


def _short(v):
    """Numbers with three digits, so that a request stays small."""
    if isinstance(v, dict):
        return {k: _short(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_short(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return float(f"{v:.3g}")
    return v.item() if isinstance(v, np.generic) else v


def ask(graph, vessels, about="", key=None, progress=lambda turn: None) -> dict:
    """The proposal of the model: ``openings``, ``rest`` ("source", "sink" or "neither"), ``summary`` and ``tokens``.

    ``progress`` is called with the number of each answer, and may raise to stop.
    """
    try:
        import anthropic
        from anthropic import beta_tool
        from anthropic.lib.tools import ToolError
    except ImportError:
        raise ImportError('this needs one more package: pip install "anthropic>=2.2"') from None
    tools = Tools(graph)

    def use(tool, *given):
        try:
            return tool(*given)
        except ValueError as e:  # the model reads this and tries again
            raise ToolError(str(e)) from None

    @beta_tool
    def vessel_ends(first: int = 0) -> str:
        """List the vessel ends, the widest first, 100 at a time.

        Args:
            first: How many to skip.
        """
        return use(tools.vessel_ends, first)

    @beta_tool
    def follow(node: int, vessels: int = 8) -> str:
        """Follow the graph from a vessel end or branch point, taking the widest vessel at each branch point.

        Args:
            node: Number of the node to start from.
            vessels: How many vessels to follow.
        """
        return use(tools.follow, node, vessels)

    @beta_tool
    def try_directions(sources: list[int], sinks: list[int], rest: Rest) -> str:
        """Direct the graph with these sources and sinks, and report what blood reaches and how it divides.

        Args:
            sources: Node numbers of vessel ends where blood enters.
            sinks: Node numbers of vessel ends where blood leaves.
            rest: Role of all remaining ends: "source", "sink" or "neither".
        """
        return use(tools.try_directions, sources, sinks, rest)

    @beta_tool
    def propose(openings: list[Mark], rest: Rest, summary: str) -> str:
        """Give the proposal to the researcher. Call it once, at the end.

        Args:
            openings: The sources and sinks that matter, each with a reason.
            rest: Role of all remaining ends: "source", "sink" or "neither".
            summary: Two or three plain sentences: what you propose, how sure it is, and what would settle the doubts.
        """
        return use(tools.propose, openings, rest, summary)

    question = (
        f"The scan shows {_KINDS[vessels]}.\n"
        f"What the researcher says about it: {about.strip() or 'nothing'}\n\n"
        f"The graph, with lengths in {graph.unit}:\n{json.dumps(_short(tools.overview()))}"
    )
    tokens, message = 0, None
    try:
        with anthropic.Anthropic(api_key=key or None) as client:
            runner = client.beta.messages.tool_runner(
                model=MODEL,
                max_tokens=16000,
                max_iterations=_TURNS,
                system=_TASK,
                output_config=dict(effort="medium"),
                cache_control=dict(type="ephemeral"),
                tools=[vessel_ends, follow, try_directions, propose],
                messages=[dict(role="user", content=question)],
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                thread=False,  # nothing is kept at the service between two answers
            )
            try:
                progress(1)
                for turn, message in enumerate(runner, 2):
                    u = message.usage
                    tokens += u.input_tokens + u.output_tokens
                    tokens += (u.cache_read_input_tokens or 0) + (u.cache_creation_input_tokens or 0)
                    if tools.proposal:
                        break
                    progress(turn)
            finally:
                runner.close()
    except anthropic.AuthenticationError:
        raise RuntimeError("The AI service did not accept this key.") from None
    except anthropic.PermissionDeniedError:
        raise RuntimeError("This key may not use the AI model.") from None
    except anthropic.RateLimitError:
        raise RuntimeError("The AI service has reached the limit of this key. Try again later.") from None
    except anthropic.APIStatusError as e:
        raise RuntimeError(f"The AI service answered: {e.message}") from None
    except anthropic.APIConnectionError:
        raise RuntimeError("The AI service cannot be reached. Is this computer online?") from None
    if not tools.proposal:
        if message is not None and message.stop_reason == "refusal":
            raise RuntimeError("The AI service declined this request.")
        raise RuntimeError("The AI gave no proposal. Try again, or say more about the scan.")
    return dict(tools.proposal, tokens=tokens)
