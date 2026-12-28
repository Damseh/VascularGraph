"""Samples, the quick check, whole runs, comparison and conversion to other forms."""

import csv
import json
import warnings
import xml.etree.ElementTree as ET

import networkx as nx
import numpy as np
import pytest

import vascgraph
from vascgraph import VesselGraph, Volume
from vascgraph.__main__ import main
from vascgraph.pipeline import _names, _stem, find_scans


@pytest.fixture
def scan(tree):
    return Volume(tree[0].astype("u1"), (1, 1, 1), "um", "tree.nii.gz")


def test_samples():
    for name, s in vascgraph.SAMPLES.items():
        assert s.licence and s.source.count("https://") == 1
        if s.url:
            assert len(s.sha256) == 64 and s.megabytes
            continue
        v = vascgraph.sample(name)
        assert v.name == name and v.spacing and v.unit in ("um", "mm")
        assert s.raw == (v.data.max() > 1)
    a, b = vascgraph.sample("two-photon"), vascgraph.sample("two-photon-map")
    assert a.data.shape == b.data.shape and a.data[b.data > 0].mean() > 3 * a.data[b.data == 0].mean()
    with pytest.raises(ValueError, match="light-sheet"):
        vascgraph.sample("nothing")


def test_masks(monkeypatch):
    from vascgraph import samples

    mask = vascgraph.sample_mask("mra-head")
    assert mask.data.shape == (160, 448, 350) and 0.1 < (mask.data > 0).mean() < 0.4
    assert vascgraph.sample_mask("two-photon") is None
    scan = Volume(np.zeros((128, 448, 448), "u2"), (0.5, 0.5, 0.8), "mm")
    monkeypatch.setattr(samples, "sample", lambda name: scan)
    oval = vascgraph.sample_mask("mra-kitware")
    assert oval.data.shape == scan.data.shape and oval.spacing == scan.spacing
    assert oval.data[36, 235, 217] == 1 and oval.data[36, 235, 5] == 0 and 0.1 < oval.data.mean() < 0.4


def test_sample_download(tmp_path, monkeypatch):
    import dataclasses
    import hashlib

    from vascgraph import samples

    source = vascgraph.save_volume(Volume(np.ones((4, 5, 6), "u1"), (1, 1, 1), "mm"), tmp_path / "a.nii.gz")
    monkeypatch.setenv("VASCGRAPH_CACHE", str(tmp_path / "cache"))
    good = dataclasses.replace(
        samples.SAMPLES["mra-head"],
        url=source.as_uri(),
        sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    )
    monkeypatch.setitem(samples.SAMPLES, "good", good)
    monkeypatch.setitem(samples.SAMPLES, "bad", dataclasses.replace(good, sha256="0" * 64))
    with pytest.warns(UserWarning, match="downloading"):
        assert vascgraph.sample("good").data.shape == (4, 5, 6)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        vascgraph.sample("good")  # from the cache
    with pytest.warns(UserWarning), pytest.raises(OSError, match="damaged"):
        vascgraph.sample("bad")
    assert len(list((tmp_path / "cache").iterdir())) == 1


def test_check(capsys, monkeypatch):
    assert vascgraph.check()
    said = capsys.readouterr().out
    assert said.count("  ok ") >= 4 and "FAILED" not in said
    monkeypatch.setattr(vascgraph, "load", lambda path: 1 / 0)
    assert main(["check"]) == 1
    assert "FAILED  files: ZeroDivisionError" in capsys.readouterr().out


def test_process(scan, graph, tmp_path):
    r = vascgraph.process(scan, tmp_path / "new" / "out", save=("npz", "csv", "vessels", "map", "vtp", "stl"))
    names = [p.name for p in r.files]
    assert names == [
        "tree_nodes.csv",
        "tree_edges.csv",
        "tree_vessels.csv",
        "tree_graph.vtp",
        "tree_surface.stl",
        "tree_graph.npz",
    ]
    assert all(p.is_file() for p in r.files) and r.vessels is r.volume  # no map: the scan is one
    np.testing.assert_array_equal(vascgraph.load(r.files[-1]).positions, graph.positions)
    assert vascgraph.process(scan).files == []
    even = vascgraph.process(scan, node_spacing=2).graph
    assert even.info["node_spacing"] == 2
    with pytest.raises(ValueError, match="doc"):
        vascgraph.process(scan, tmp_path, save="doc")


def test_only_the_largest_part(two_trees, tmp_path, capsys):
    volume, both = two_trees
    assert both.n_parts == 2
    g = vascgraph.process(volume, largest_part=True, node_spacing=2).graph
    assert g.n_parts == 1 and g.info["node_spacing"] == 2 and 0.5 < g.info["largest_part"]["length_share"] < 1
    f, out = str(vascgraph.save_volume(volume, tmp_path / "two.nii")), str(tmp_path / "out")
    assert main(["batch", f, "--out", out]) == 0
    assert vascgraph.process_folder([f], out, extract_options=dict(margin=16))[0]["parts"] == 2
    assert main(["batch", f, "--out", out, "--largest-part"]) == 0
    with open(tmp_path / "out" / "summary.csv", newline="", encoding="utf-8") as table:
        (row,) = csv.DictReader(table)
    assert (row["status"], row["parts"], row["parts_before"]) == ("done", "1", "2")
    assert 0.5 < float(row["length_share"]) < 1


def test_own_segmentation(scan, tmp_path):
    raw = Volume(scan.data * np.uint8(200) + np.uint8(20), (1, 1, 2), "um", "raw.tif")
    r = vascgraph.process(
        raw, tmp_path, segment=lambda v: v.data > 100, spacing=(2, 2, 2), unit="mm", name="mine"
    )
    assert r.graph.unit == "mm" and r.graph.voxel == 2 and len(r.graph.junctions) == 4
    saved = vascgraph.read_volume(tmp_path / "mine_map.nii.gz")
    assert saved.spacing == (2, 2, 2) and saved.unit == "mm"
    np.testing.assert_array_equal(saved.data, scan.data)
    assert raw.spacing == (1, 1, 2)  # what came in stays as it was
    with pytest.raises(ValueError, match="shape"):
        vascgraph.process(raw, segment=lambda v: v.data[1:])
    with pytest.raises(ValueError, match="segment_options"):
        vascgraph.process(raw, segment=lambda v: v.data, segment_options=dict(threshold=0.3))


def test_folder(scan, tmp_path):
    scans, out = tmp_path / "scans", tmp_path / "out"
    scans.mkdir()
    for name in ("a.nii.gz", "a.nii", "b.nii"):
        vascgraph.save_volume(scan, scans / name)
    (scans / "broken.nii").write_bytes(b"nothing")
    (scans / "notes.txt").write_text("not a scan")
    rows = vascgraph.process_folder(scans, out)
    assert [r["name"] for r in rows] == ["a_nii", "a_nii_gz", "b", "broken"]
    assert [r["status"] for r in rows] == ["done"] * 3 + ["failed"]
    assert rows[0]["junctions"] == 4 and "broken" in rows[3]["error"]
    with open(out / "summary.csv", newline="", encoding="utf-8") as f:
        table = list(csv.DictReader(f))
    assert len(table) == 4 and table[2]["junctions"] == "4" and table[3]["status"] == "failed"
    status = lambda **o: [r["status"] for r in vascgraph.process_folder(scans, out, **o)][:3]
    assert status() == ["done before"] * 3
    vascgraph.save_volume(Volume(scan.data[:80], scan.spacing, "um"), scans / "b.nii")
    assert status() == ["done before", "done before", "done"]
    assert status(node_spacing=2) == ["done"] * 3  # other settings
    (scans / "none").mkdir()
    with pytest.raises(ValueError, match="no scans"):
        vascgraph.process_folder(scans / "none", out)


def test_names(tmp_path):
    assert (
        _stem("brain.ome.zarr") == "brain.ome"
        and _stem("x.nii.gz") == "x"
        and _stem("two-photon") == "two-photon"
    )
    a, b = tmp_path / "1" / "s.tif", tmp_path / "2" / "s.tif"
    assert _names([a, b]) == ["s_tif", "s_tif_2"]
    for name in ("p.hdr", "p.img", "q.img", ".hidden.nii"):
        (tmp_path / name).touch()
    (tmp_path / "out").mkdir()
    assert [p.name for p in find_scans(tmp_path, tmp_path / "out")] == ["p.hdr", "q.img"]


def test_commands(tmp_path, capsys):
    assert main(["samples"]) == 0
    assert "light-sheet" in capsys.readouterr().out
    assert main(["demo", "two-photon-map", str(tmp_path / "demo")]) == 0
    assert "junctions" in capsys.readouterr().out and len(list((tmp_path / "demo").iterdir())) == 6
    volume = Volume(vascgraph.synthetic_vessels(48)[0].astype("u1"), (1, 1, 1), "um")
    f = str(vascgraph.save_volume(volume, tmp_path / "s.nii"))
    assert main(["batch", f, "--out", str(tmp_path / "b"), "--save", "swc", "--spacing", "2,2,2"]) == 0
    assert {p.name for p in (tmp_path / "b").iterdir()} == {"s_graph.swc", "s_graph.npz", "summary.csv"}
    assert main(["batch", f, str(tmp_path / "none.nii"), "--out", str(tmp_path / "b")]) == 1
    assert "none: FAILED" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["batch", f, "--out", "x", "--dark"])


def test_settings_reach_the_model(tmp_path, monkeypatch):
    from vascgraph import pipeline

    seen = []

    def model(volume, **options):
        seen.append(options)
        return Volume((volume.data > 70).astype("u1"), volume.spacing, volume.unit, "map")

    monkeypatch.setattr(pipeline, "_segment", model)
    assert main(["demo", "two-photon", str(tmp_path / "a")]) == 0
    assert seen[0]["model"] == "vesselfm" and seen[0]["scales"] == (1, 0.5)
    f = str(vascgraph.save_volume(vascgraph.sample("two-photon"), tmp_path / "s.nii"))
    assert main(["batch", f, "--out", str(tmp_path / "b"), "--segment", "vesselfm", "--scales", "1,0.5"]) == 0
    assert seen[1]["scales"] == (1, 0.5)
    with pytest.raises(SystemExit):
        main(["batch", f, "--out", "x", "--segment", "vesselfm", "--scales", "half"])


def test_compare(tree, graph):
    truth = VesselGraph(tree[1].positions, tree[1].radii, tree[1].edges, "voxel")
    s = vascgraph.compare(graph, truth)
    assert s["precision"] > 0.98 and s["recall"] > 0.95 and s["distance"] < 1 and s["radius_error"] < 0.15
    assert s["junction_recall"] == s["junction_precision"] == 1
    same = vascgraph.compare(graph, graph, tolerance=0.1)
    assert same["f1"] == 1 and same["distance"] < 1e-9
    away = VesselGraph(graph.positions + 500, graph.radii, graph.edges, "voxel", graph.info)
    assert vascgraph.compare(away, graph)["f1"] == 0
    # half of a straight line
    line = lambda x: VesselGraph([[0, 0, 0], [x, 0, 0]], [1, 1], [[0, 1]])
    half = vascgraph.compare(line(50), line(100), tolerance=1)
    assert half["precision"] == 1 and half["recall"] == pytest.approx(0.51, abs=0.01)
    assert np.isnan(half["junction_recall"])
    with pytest.raises(ValueError, match="tolerance"):
        vascgraph.compare(line(50), line(100))
    with pytest.raises(ValueError, match="units"):
        vascgraph.compare(graph, tree[1])
    # two branch points beside one true one: only one of them is right
    star = lambda c: ([[c, 0, 0], [c, 9, 0], [c, -9, 0], [c, 0, 9]], [[0, 1], [0, 2], [0, 3]])
    (p, e), (q, _) = star(0), star(0.5)
    two = VesselGraph(p + q, np.ones(8), e + [[a + 4, b + 4] for a, b in e])
    s = vascgraph.compare(two, VesselGraph(p, np.ones(4), e), tolerance=1)
    assert s["junction_precision"] == 0.5 and s["junction_recall"] == 1


def test_networkx_and_scipy(graph):
    back = VesselGraph.from_networkx(graph.to_networkx())
    np.testing.assert_allclose(back.positions, graph.positions)
    assert back.n_edges == graph.n_edges and back.unit == graph.unit
    old = nx.Graph()  # as the first VascGraph makes them
    old.add_node("a", pos=np.array([1, 2, 3]), r=2.0)
    old.add_node("b", pos=(4, 5, 6))
    old.add_edge("a", "b")
    g = VesselGraph.from_networkx(old, "um")
    assert g.positions.tolist() == [[1, 2, 3], [4, 5, 6]] and g.radii.tolist() == [2, 0] and g.unit == "um"
    old.add_node("c")
    with pytest.raises(ValueError, match="'c'"):
        VesselGraph.from_networkx(old)
    m = graph.to_scipy()
    assert (m != m.T).nnz == 0 and m.nnz == 2 * graph.n_edges
    assert m.sum() / 2 == pytest.approx(graph.total_length)


def test_pandas(graph):
    pytest.importorskip("pandas")
    nodes, edges, vessels = graph.to_pandas()
    assert len(nodes) == graph.n_nodes and (nodes.degree > 2).sum() == 4
    assert len(vessels) == len(graph.vessels())
    np.testing.assert_allclose(edges.groupby("vessel").length.sum(), vessels.length)


def test_vtp(graph, tmp_path):
    import base64

    root = ET.parse(graph.save(tmp_path / "g.vtp")[0]).getroot()
    arrays = {}
    for a in root.iter("DataArray"):
        raw = base64.b64decode(a.text)
        assert int.from_bytes(raw[:8], "little") == len(raw) - 8
        arrays[a.get("Name")] = np.frombuffer(raw[8:], "<f4" if a.get("type") == "Float32" else "<i8")
    np.testing.assert_allclose(arrays["Points"].reshape(-1, 3), graph.positions, rtol=1e-6)
    lines = np.split(arrays["connectivity"], arrays["offsets"][:-1])
    pairs = {tuple(sorted(p)) for one in lines for p in zip(one.tolist(), one[1:].tolist())}
    assert pairs == {tuple(sorted(e)) for e in graph.edges.tolist()}
    known = sorted((v["length"], v["mean_radius"]) for v in graph.vessels())
    np.testing.assert_allclose(sorted(zip(arrays["length"], arrays["mean_radius"])), known, rtol=1e-5)
    VesselGraph([], [], []).save(tmp_path / "empty.vtp")


def test_swc(graph, tmp_path):
    g = VesselGraph(graph.positions, graph.radii, graph.edges, "mm")
    with pytest.warns(UserWarning, match="1 links"):
        g.save(tmp_path / "g.swc")
    rows = [r.split() for r in (tmp_path / "g.swc").read_text().splitlines() if r[0] != "#"]
    assert len(rows) == g.n_nodes and [int(r[0]) for r in rows] == list(range(1, len(rows) + 1))
    parents = [int(r[6]) for r in rows]
    assert parents.count(-1) == g.n_parts and all(p < i for i, p in enumerate(parents, 1))
    xyz = np.array([r[2:5] for r in rows], float)
    away = np.linalg.norm(xyz[:, None] / 1000 - g.positions, axis=-1)
    assert away.min(0).max() < 1e-3 and away.min(1).max() < 1e-3  # micrometres in the file
    length = sum(np.linalg.norm(xyz[i] - xyz[p - 1]) for i, p in enumerate(parents) if p > 0) / 1000
    assert 0 < g.total_length - length < 10


def test_info_of_a_batch_is_plain(scan, tmp_path):
    f = vascgraph.save_volume(scan, tmp_path / "s.nii")
    vascgraph.process_folder([f], tmp_path / "o", segment=lambda v: v.data)
    info = vascgraph.load(tmp_path / "o" / "s_graph.npz").info
    assert "lambda" in json.loads(info["batch"]["settings"])["segment"]
