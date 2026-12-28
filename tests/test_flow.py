"""Directions, branching levels and suggestions for sources and sinks."""

import csv
import warnings

import networkx as nx
import numpy as np
import pytest

import vascgraph
from vascgraph import DirectedGraph, VesselGraph
from vascgraph.flow import directed_paths


def fork():
    """A trunk 0-1-2 that divides into 2-3 and 2-4, where 4 divides into 5 and 6."""
    p = [[0, 0, 0], [0, 0, 5], [0, 0, 10], [5, 0, 15], [-5, 0, 15], [-9, 0, 20], [-1, 0, 20]]
    return VesselGraph(p, [3, 3, 3, 1, 2, 1, 1], [(1, 0), (1, 2), (3, 2), (2, 4), (5, 4), (4, 6)], "um")


def test_levels_and_directions_of_a_tree():
    g = fork()
    d = g.directed([0])
    assert isinstance(d, DirectedGraph) and g.sources == [] and d.sources == [0]
    assert d.edges.tolist() == [[0, 1], [1, 2], [2, 3], [2, 4], [4, 5], [4, 6]]
    assert d.levels.tolist() == [1, 1, 2, 2, 3, 3] and d.node_levels.tolist() == [1, 1, 1, 2, 2, 3, 3]
    assert d.certain.all() and d.carries.all() and d.flow is None
    back = g.directed(sinks=[0])  # a vein: the same tree with the blood running the other way
    assert (back.edges == d.edges[:, ::-1]).all() and (back.levels == d.levels).all()
    both = g.directed([0], [3, 5, 6], levels_from="sinks")
    assert both.levels.tolist() == [3, 3, 1, 2, 1, 1] or both.levels[2] == 1
    assert both.flow[0] == pytest.approx(1) and both.flow[2] + both.flow[3] == pytest.approx(1)
    assert both.pressure[0] == 1 and both.pressure[3] == 0 and 0 < both.pressure[2] < 1


def test_dead_ends_and_unreached_parts():
    g = fork()
    d = g.directed([0], [3])
    assert d.carries.tolist() == [True, True, True, False, False, False]
    clean = d.without_dead_ends()
    assert clean.n_nodes == 4 and clean.directed().summary()["carries_share"] == 1
    far = VesselGraph(
        np.vstack([g.positions, [[90, 0, 0], [90, 0, 9]]]), [*g.radii, 1, 1], [*g.edges, (7, 8)]
    )
    s = far.directed([0]).summary()
    assert s["reached_share"] < 1 and far.directed([0]).levels[-1] == 0
    with pytest.warns(UserWarning, match="no source is connected"):
        far.directed([0], [8])


@pytest.mark.parametrize(
    ("sources", "sinks", "problem"),
    [([], [], "at least one"), ([0], [0], "both|cannot be"), ([99], [], "no node"), ([-1], [], "no node")],
)
def test_wrong_marks(sources, sinks, problem):
    with pytest.raises(ValueError, match=problem):
        fork().directed(sources, sinks)
    with pytest.raises(TypeError):
        fork().directed([0.5])


@pytest.mark.filterwarnings("ignore:no source is connected")
def test_random_networks_against_every_path():
    rng = np.random.default_rng(0)
    done = 0
    for _ in range(300):
        n = int(rng.integers(4, 12))
        net = nx.gnm_random_graph(n, int(rng.integers(n - 1, 2 * n)), seed=int(rng.integers(1e9)))
        e = np.array(net.edges)
        pick = rng.permutation(np.unique(e)).tolist()
        a, b = int(rng.integers(1, 3)), int(rng.integers(1, 3))
        sources, sinks = pick[:a], pick[a : a + b]
        if not sinks:
            continue
        g = VesselGraph(rng.random((n, 3)) * 10, rng.uniform(1, 4, n), e)
        d = g.directed(sources, sinks)
        name = lambda v, s=sources, t=sinks: "S" if v in s else "T" if v in t else v
        joined = nx.MultiGraph()
        joined.add_nodes_from("ST")
        for k, (i, j) in enumerate(e.tolist()):
            joined.add_edge(name(i), name(j), key=k)
        want = np.zeros(len(e), bool)
        for path in nx.all_simple_edge_paths(joined, "S", "T"):
            want[[k for *_, k in path]] = True
        assert (want == d.carries).all()
        assert nx.is_directed_acyclic_graph(nx.DiGraph(d.edges.tolist()))
        balance = np.zeros(n)
        np.add.at(balance, d.edges[:, 0], d.flow)
        np.add.at(balance, d.edges[:, 1], -d.flow)
        inner = [v for v in range(n) if v not in [*sources, *sinks]]
        assert np.abs(balance[inner]).max(initial=0) < 1e-9
        assert not want.any() or balance[sources].sum() == pytest.approx(1)
        # what is called certain does not change with the radii
        other = VesselGraph(g.positions, rng.uniform(0.3, 6, n), e).directed(sources, sinks)
        assert (other.edges[d.certain] == d.edges[d.certain]).all()
        done += 1
    assert done > 250


def test_ring_vessels_have_no_closed_circuit():
    ring = VesselGraph(
        [[0, 0, 0], [0, 0, 1], [1, 0, 2], [1, 0, 3], [-1, 0, 3], [-1, 0, 2]],
        np.ones(6),
        [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 1)],
    )
    assert nx.is_directed_acyclic_graph(ring.directed([0]).to_networkx())


def test_files_keep_the_directions(graph, tmp_path):
    ends = graph.ends.tolist()
    for d in (graph.directed(ends[:2], ends[2:]), graph.directed(ends[:1])):
        for kind in ("npz", "json"):
            back = vascgraph.load(d.save(tmp_path / f"a.{kind}")[0])
            assert isinstance(back, DirectedGraph) and back.sources == d.sources and back.sinks == d.sinks
            for name in ("edges", "levels", "carries", "certain", "flow", "pressure"):
                a, b = getattr(d, name), getattr(back, name)
                assert (a is None and b is None) or np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), name
        assert "NaN" not in (tmp_path / "a.json").read_text()
        with open(d.save(tmp_path / "a.csv")[1], newline="") as f:
            rows = list(csv.DictReader(f))
        assert [[int(r["from"]), int(r["to"]), int(r["level"])] for r in rows] == [
            [*e, k] for e, k in zip(d.edges.tolist(), d.levels.tolist())
        ]
        net = d.to_networkx()
        assert net.is_directed() and set(net.edges) == set(map(tuple, d.edges.tolist()))
        assert VesselGraph.from_networkx(net).sources == d.sources
        d.save(tmp_path / "a.graphml")
        assert nx.read_graphml(tmp_path / "a.graphml").is_directed()
        _, edges, _ = d.to_pandas()
        assert edges["from"].tolist() == d.edges[:, 0].tolist() and (edges["level"] == d.levels).all()
        assert d.to_scipy().nnz == d.n_edges
        assert 'Name="level"' in d.save(tmp_path / "a.vtp")[0].read_text()
        path, start, row = directed_paths(d)
        steps = {tuple(e) for e in d.edges.tolist()}
        for s, e, r in zip(start[:-1], start[1:], row):
            way = [tuple(p) for p in np.stack([path[s : e - 1], path[s + 1 : e]], 1).tolist()]
            assert steps.issuperset(way) and tuple(d.edges[r].tolist()) in way
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        text = d.save(tmp_path / "a.swc")[0].read_text().splitlines()
    first = [float(v) for v in text[2].split()]
    assert np.allclose(first[2:5], d.positions[d.sources[0]], atol=1e-3) and first[6] == -1


def test_marks_follow_the_graph(two_trees):
    g = two_trees[1]
    ends = g.ends.tolist()
    d = g.directed(ends[:1], ends[1:])
    even = d.resample(1)
    assert np.allclose(even.positions[even.sources], d.positions[d.sources])
    assert even.directed().n_edges == even.n_edges
    main = d.largest_part()
    lost = [n for n in ends if g.parts[n] != np.argmax(np.bincount(g.parts))]
    assert len(main.sources) + len(main.sinks) == len(ends) - len(lost)
    middle = next(n for n in range(g.n_nodes) if g.degrees[n] == 2)
    kept = g.directed([middle]).resample(3)
    assert np.allclose(kept.positions[kept.sources[0]], g.positions[middle])


def test_suggestions():
    g = fork()
    found = vascgraph.suggest_openings(g, "arteries")
    assert [(o.node, o.role) for o in found if o.role == "source"] == [(0, "source")]
    assert {o.node for o in found if o.role == "sink"} == {3, 5, 6}
    assert found[0].at_border and found[0].confidence == "high"
    assert {o.role for o in vascgraph.suggest_openings(g, "veins") if o.node == 0} == {"sink"}
    assert all(o.role is None for o in vascgraph.suggest_openings(g, "both"))
    assert vascgraph.suggest_openings(VesselGraph([], [], [])) == []
    with pytest.raises(ValueError, match="vessels must be"):
        vascgraph.suggest_openings(g, "lungs")
