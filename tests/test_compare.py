"""The measures of the paper, on graphs where the answer is known."""

import shutil
from pathlib import Path

import numpy as np
import pytest

import vascgraph
from vascgraph import VesselGraph
from vascgraph.__main__ import main

JAR = Path(__file__).parents[1] / "legacy/VascGraph/GraphValidation/DiademMetric.jar"
needs_diadem = pytest.mark.skipif(
    not (shutil.which("java") and JAR.is_file()), reason="needs Java and the DIADEM program"
)
NETMETS = ("gfnr", "gfpr", "cfnr", "cfpr")


def lines(points, links, radius=1.0, unit="um", step=1.0):
    """A graph with straight vessels between points."""
    points = np.array(points, float)
    g = VesselGraph(points, np.full(len(points), radius), links, unit, dict(spacing=[1, 1, 1]))
    return g.resample(step)


H = [[0, 0, 0], [40, 0, 0], [80, 0, 0], [40, 30, 0], [80, 30, 0], [40, 60, 0]]
LINKS = [(0, 1), (1, 2), (1, 3), (3, 4), (3, 5)]  # two branch points and four ends


def score(graph, truth, tolerance=3):
    s = vascgraph.compare(graph, truth, tolerance=tolerance)
    return [s[k] for k in NETMETS]


def test_same_graph_with_other_nodes():
    truth = lines(H, LINKS)
    assert score(truth, truth) == [0, 0, 0, 0]
    order = np.random.default_rng(0).permutation(truth.n_nodes)
    number = np.argsort(order)
    mixed = VesselGraph(truth.positions[order], truth.radii[order], number[truth.edges], "um")
    np.testing.assert_allclose(score(mixed, truth), 0, atol=1e-12)
    np.testing.assert_allclose(score(lines(H, LINKS, step=7), truth), 0, atol=1e-9)


def test_geometry_follows_the_formula():
    truth = lines([[0, 0, 0], [1000, 0, 0]], [(0, 1)])
    for off, sigma in ((1, 3), (3, 3), (6, 3)):
        moved = lines([[0, off, 0], [1000, off, 0]], [(0, 1)])
        want = 1 - np.exp(-(off**2) / (2 * sigma**2))
        np.testing.assert_allclose(score(moved, truth, sigma)[:2], want, rtol=1e-6)


def test_missing_and_extra_vessels():
    truth, less = lines(H, LINKS), lines(H, LINKS[:-1])
    lost = 30 / truth.total_length
    fnr, fpr, cfnr, cfpr = score(less, truth)
    # (3, 5) is missing. The bend that stays at 3 does not make (1, 3) and (3, 4) wrong
    assert lost * 0.8 < fnr < lost and fpr == pytest.approx(0, abs=1e-9)
    assert cfnr == pytest.approx(1 / 5) and cfpr == 0
    assert score(truth, less) == pytest.approx([fpr, fnr, cfpr, cfnr])
    away = VesselGraph(truth.positions + 500, truth.radii, truth.edges, "um", truth.info)
    assert score(away, truth) == pytest.approx([1, 1, 1, 1])


def test_gap_and_wrong_link():
    truth = lines(H, LINKS)
    cut = [*H, [40, 14, 0], [40, 16, 0]]
    _, _, cfnr, cfpr = score(lines(cut, [*LINKS[:2], (1, 6), (7, 3), *LINKS[3:]]), truth)
    assert cfnr == pytest.approx(1 / 5) and cfpr == pytest.approx(2 / 6)  # the gap leaves two loose ends
    _, _, cfnr, cfpr = score(lines([*H, [20, 15, 0]], [*LINKS, (1, 6), (6, 3)]), truth)
    assert cfnr == 0 and cfpr == pytest.approx(1 / 6)


def test_two_vessels_between_the_same_places():
    loop = [[0, 0, 0], [30, 0, 0], [60, 20, 0], [60, -20, 0], [90, 0, 0], [120, 0, 0]]
    links = [(0, 1), (1, 2), (2, 4), (1, 3), (3, 4), (4, 5)]
    truth = lines(loop, links)
    half = lines(loop, [links[0], links[1], links[2], links[5]])
    assert score(truth, truth)[2:] == [0, 0]
    assert score(half, truth)[2:] == pytest.approx([1 / 4, 0])
    # a vessel that comes back to its branch point, and a ring without one
    lasso = lines([[0, 0, 0], [30, 0, 0], [50, 15, 0], [50, -15, 0]], [(0, 1), (1, 2), (2, 3), (3, 1)])
    ring = lines([[0, 0, 0], [30, 0, 0], [15, 30, 0]], [(0, 1), (1, 2), (2, 0)])
    assert score(lasso, lasso) == score(ring, ring) == [0, 0, 0, 0]


def test_unit_and_voxel_size_do_not_matter():
    truth, less = lines(H, LINKS, 2.0), lines(H, LINKS[:-1], 2.2)
    small = [
        VesselGraph(g.positions / 1000, g.radii / 1000, g.edges, "mm", dict(spacing=[1e-3] * 3))
        for g in (less, truth)
    ]
    a, b = vascgraph.compare(less, truth), vascgraph.compare(*small)
    lengths = {"distance", "radius_rmse"}
    for k in a:
        assert b[k] * (1000 if k in lengths else 1) == pytest.approx(a[k], abs=1e-3), k


def test_radii():
    truth = lines(H, LINKS, 2.0)
    s = vascgraph.compare(lines(H, LINKS, 2.4), truth, tolerance=3)
    assert s["radius_error"] == pytest.approx(0.2) and s["radius_rmse"] == pytest.approx(0.4)
    s = vascgraph.compare(lines(H, LINKS, 0.0), truth, tolerance=3)
    assert np.isnan(s["radius_error"]) and np.isnan(s["radius_rmse"])


def test_files_and_command(tmp_path, capsys):
    truth = lines(H, LINKS, 2.0)
    swc = truth.save(tmp_path / "t.swc")[0]
    back = vascgraph.load(swc)
    assert back.unit == "um" and back.n_edges == truth.n_edges and len(back.junctions) == 2
    np.testing.assert_allclose(score(back, truth), 0, atol=1e-9)
    graph = lines(H, LINKS[:-1], 2.0).save(tmp_path / "g.npz")[0]
    assert main(["compare", str(graph), str(swc), "--tolerance", "3"]) == 0
    assert "cfnr                0.2\n" in capsys.readouterr().out
    assert main(["compare", str(graph), str(tmp_path / "none.npz")]) == 1
    for text, message in (("1 2 0 0 0", "line 1"), ("1 2 0 0 0 1 7", "parent 7")):
        swc.write_text(text)
        with pytest.raises(ValueError, match=message):
            vascgraph.load(swc)


@needs_diadem
def test_diadem():
    truth = lines(H, LINKS, 2.0)
    kw = dict(root=(0, 0, 0), program=JAR)
    assert vascgraph.diadem(truth, truth, **kw) == 1
    less = vascgraph.diadem(lines(H, LINKS[:-1], 2.0), truth, **kw)
    assert 0.5 < less < 1
    small = [
        VesselGraph(g.positions / 1000, g.radii / 1000, g.edges, "mm", dict(spacing=[1e-3] * 3))
        for g in (lines(H, LINKS[:-1], 2.0), truth)
    ]
    assert vascgraph.diadem(*small, **kw) == less
    three = VesselGraph(H[:4], np.ones(4), [(0, 1), (1, 2), (1, 3)], "um", dict(spacing=[1, 1, 1]))
    assert vascgraph.diadem(three, three, program=JAR) == 1  # no nodes between the branch points
    with pytest.warns(UserWarning, match="1 loops were opened"):
        vascgraph.diadem(lines(H, [*LINKS, (2, 4)]), truth, **kw)


@needs_diadem
def test_diadem_on_the_trees_of_the_first_version():
    truth, graph = (vascgraph.load(JAR.with_name(f"{n}.swc")) for n in ("true", "exp"))
    # the program itself gives 0.804 for these two files with the same settings
    assert vascgraph.diadem(graph, truth, tolerance=3, root=truth.positions[0], program=JAR) == pytest.approx(
        0.804, abs=0.002
    )


def test_diadem_says_what_is_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("VASCGRAPH_DIADEM", raising=False)
    g = lines(H, LINKS)
    with pytest.raises(ValueError, match="DiademMetric.jar"):
        vascgraph.diadem(g, g)
    with pytest.raises(FileNotFoundError):
        vascgraph.diadem(g, g, program=tmp_path / "DiademMetric.jar")
