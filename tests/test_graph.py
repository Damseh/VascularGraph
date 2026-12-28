import csv

import numpy as np
import pytest

from vascgraph import VesselGraph, load


@pytest.fixture
def small():
    """A fork with a triangle at one end, and a separate ring."""
    x = [[0, 0, 0], [2, 0, 0], [4, 0, 0], [6, 3, 0], [6, -3, 0], [20, 0, 0], [22, 0, 0], [21, 2, 0]]
    e = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 2], [5, 6], [6, 7], [7, 5]]
    return VesselGraph(x, [1, 1, 1, 2, 2, 1, 1, 1], e, "um", {"source": "test"})


def test_counts(small):
    assert (small.n_nodes, small.n_edges, small.n_parts, small.n_loops) == (8, 8, 2, 2)
    assert small.junctions.tolist() == [2] and small.ends.tolist() == [0]
    assert small.degrees.tolist() == [1, 2, 3, 2, 2, 2, 2, 2]
    assert "8 nodes" in repr(small) and small.summary()["unit"] == "um"


def test_largest_part(small):
    main = small.largest_part()
    assert (main.n_nodes, main.n_edges, main.n_parts, main.n_loops) == (5, 5, 1, 1)
    np.testing.assert_array_equal(main.positions, small.positions[:5])
    np.testing.assert_array_equal(main.radii, small.radii[:5])
    np.testing.assert_array_equal(main.edges, small.edges[:5])
    share = main.total_length / small.total_length
    assert main.info["largest_part"] == {"parts": 2, "length_share": pytest.approx(share)}
    assert main.unit == "um" and small.n_nodes == 8 and "largest_part" not in small.info
    assert main.largest_part().info == main.info  # a second time changes nothing


def test_largest_part_is_the_longest_not_the_one_with_most_nodes():
    x = [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [0, 9, 0], [50, 9, 0], [7, 7, 7]]
    g = VesselGraph(x, range(7), [[0, 1], [1, 2], [2, 3], [5, 4]])
    main = g.largest_part()
    assert main.positions[:, 0].tolist() == [0, 50] and main.edges.tolist() == [[1, 0]]
    assert main.radii.tolist() == [4, 5] and main.info["largest_part"]["parts"] == 3


def test_largest_part_without_links():
    assert VesselGraph(np.zeros((0, 3)), [], []).largest_part().n_nodes == 0
    assert VesselGraph([[0, 0, 0], [5, 0, 0]], [1, 1], []).largest_part().n_nodes == 1


def test_vessels(small):
    v = small.vessels()
    assert len(v) == 3
    assert sum(b["length"] for b in v) == pytest.approx(small.total_length)
    line = next(b for b in v if 0 in b["nodes"])
    assert line["nodes"].tolist() == [0, 1, 2]
    assert (line["length"], line["tortuosity"], line["mean_radius"]) == (4, 1, 1)
    assert line["volume"] == pytest.approx(4 * np.pi)
    assert sum(b["tortuosity"] == float("inf") for b in v) == 2


def test_vessels_use_every_edge_once(graph):
    v = graph.vessels()
    assert sum(len(b["nodes"]) - 1 for b in v) == graph.n_edges
    assert len(v) == 9


@pytest.mark.parametrize("kind", ["npz", "json"])
def test_save_and_load(graph, tmp_path, kind):
    (f,) = graph.save(tmp_path / f"g.{kind}")
    h = load(f)
    np.testing.assert_array_equal(h.positions, graph.positions)
    np.testing.assert_array_equal(h.edges, graph.edges)
    np.testing.assert_array_equal(h.radii, graph.radii)
    assert h.unit == graph.unit and h.info["vessel_voxels"] == graph.info["vessel_voxels"]


def test_csv(small, tmp_path):
    nodes, edges = small.save(tmp_path / "a.csv")
    rows = list(csv.DictReader(nodes.read_text().splitlines()))
    assert len(rows) == 8 and rows[3]["y_um"] == "3" and rows[2]["degree"] == "3"
    assert sum(
        float(r["length_um"]) for r in csv.DictReader(edges.read_text().splitlines())
    ) == pytest.approx(small.total_length, rel=1e-4)


def test_networkx_and_graphml(small, tmp_path):
    nx = pytest.importorskip("networkx")
    g = small.to_networkx()
    assert nx.number_connected_components(g) == 2 and g.nodes[3]["radius"] == 2
    (f,) = small.save(tmp_path / "a.graphml")
    assert nx.read_graphml(f).number_of_edges() == 8


def test_wrong_graphs(small, tmp_path):
    with pytest.raises(ValueError, match="radii"):
        VesselGraph([[0, 0, 0]], [], [])
    with pytest.raises(ValueError, match="does not exist"):
        VesselGraph([[0, 0, 0]], [1], [[0, 1]])
    with pytest.raises(ValueError, match="cannot write"):
        small.save(tmp_path / "a.xyz")
    with pytest.raises(ValueError, match="cannot read"):
        load(tmp_path / "a.csv")


def test_empty_graph(tmp_path):
    g = VesselGraph(np.zeros((0, 3)), [], np.zeros((0, 2)))
    (f,) = g.save(tmp_path / "e.npz")
    assert load(f).n_nodes == 0
