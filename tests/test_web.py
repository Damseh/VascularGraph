"""The browser interface, asked the way a browser asks it."""

import base64
import gzip
import http.client
import io
import itertools
import json
import os
import re
import struct
import subprocess
import sys
import time
import urllib.parse
import zipfile

import numpy as np
import pytest

import vascgraph
from vascgraph.web import measure, share
from vascgraph.web.pyramid import BRICK, Pyramid, look
from vascgraph.web.server import Server


class Page:
    def __init__(self, server):
        self.server, self.key = server, server.key

    def ask(self, method, path, body=None, headers=(), key=True, raw=False):
        c = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=60)
        h = dict(headers)
        if key:
            h["Cookie"] = f"vascgraph-{self.server.server_port}={self.key}"
        c.request(method, path, body if raw or body is None else json.dumps(body), h)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r, data

    def get(self, path):
        r, data = self.ask("GET", path)
        assert r.status == 200, data
        return json.loads(data) if r.headers["Content-Type"] == "application/json" else data

    def post(self, path, body=None):
        r, data = self.ask("POST", path, {} if body is None else body)
        assert r.status == 200, data
        return data

    def wait(self):
        end = time.time() + 120
        while (s := self.get("/api/state"))["busy"]:
            assert time.time() < end
            time.sleep(0.02)
        return s


@pytest.fixture
def page():
    server = Server()
    server.start()
    yield Page(server)
    server.close()


@pytest.fixture
def tree_file(tree, tmp_path):
    f = tmp_path / "tree.npy"
    np.save(f, tree[0].astype("u1"))
    return f


# ---- who may ask


def test_only_this_page_may_ask(page):
    assert page.ask("GET", "/api/state", key=False)[0].status == 403
    assert page.ask("GET", "/", key=False)[0].status == 403
    assert page.ask("GET", "/api/state", headers={"Host": "evil.example"})[0].status == 403
    assert page.ask("POST", "/api/stop", {}, {"Origin": "http://evil.example"})[0].status == 403
    mine = f"http://127.0.0.1:{page.server.server_port}"
    assert page.ask("POST", "/api/stop", {}, {"Origin": mine})[0].status == 200


def test_first_visit_moves_the_key_to_a_cookie(page):
    r, _ = page.ask("GET", f"/?key={page.key}", key=False)
    assert r.status == 303 and r.headers["Location"] == "/"
    assert page.key in r.headers["Set-Cookie"] and "HttpOnly" in r.headers["Set-Cookie"]


def test_pages(page):
    assert b"<title>VascGraph" in page.get("/")
    for name in ("app.js", "scene.js", "slices.js", "style.css", "icon.svg", "vendor/three.module.min.js"):
        assert page.get(f"/static/{name}")
    for bad in ("../server.py", "..%2fserver.py", "none.js"):
        assert page.ask("GET", f"/static/{bad}")[0].status == 404
    assert ".czi" in page.get("/api/about")["formats"]


# ---- the volume


def test_bricks_hold_the_volume():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 255, (70, 130, 150), "u1")
    p = Pyramid(a, (1, 1, 1), low=0, high=255)
    assert p.dims[-1] == (18, 33, 38) and p.levels[0] is None
    b = np.frombuffer(p.brick(0, 1, 1, 0), "u1").reshape((BRICK + 2,) * 3)
    np.testing.assert_array_equal(b[1:65, 1:65, 1:65], a[:64, 64:128, 64:128])
    np.testing.assert_array_equal(b[1:65, 1:65, 0], a[:64, 64:128, 63])
    even = a[:70, :130, :150].astype("f8").reshape(35, 2, 65, 2, 75, 2).mean((1, 3, 5))
    assert abs(p.levels[1].astype(float) - even).max() <= 0.5
    for z, y, x in np.ndindex(p.grids[0]):
        assert (
            p.maxima[0][z, y, x] == a[z * 64 : z * 64 + 64, y * 64 : y * 64 + 64, x * 64 : x * 64 + 64].max()
        )
    with pytest.raises(IndexError):
        p.brick(0, 9, 0, 0)


def test_coarse_axes_are_halved_later():
    p = Pyramid(np.zeros((40, 300, 300), "f4"), (0.5, 0.5, 2))
    assert p.factors[1] == (1, 2, 2) and p.dims[1] == (40, 150, 150)
    assert max(p.dims[-1]) <= BRICK


@pytest.mark.parametrize("dtype", ["?", "u1", "i2", ">u2", "f4", "i8"])
def test_every_voxel_type(dtype):
    a = np.arange(4 * 5 * 6).reshape(4, 5, 6).astype(dtype)
    p = Pyramid(a, (1, 1, 1), low=0, high=119)
    b = p.slice("z", 3)[0]
    assert b.dtype == np.uint8 and b[-1, -1] == (2 if dtype == "?" else 255)


def test_maps_and_images_are_told_apart(tree):
    assert look(tree[0])["is_map"]
    labels = np.zeros((20, 50, 50), "u1")
    labels[5:9, 5:20, 5:20] = np.arange(15)
    assert look(labels)["is_map"]
    noise = np.random.default_rng(0).normal(100, 20, (20, 50, 50))
    found = look(noise)
    assert not found["is_map"] and 30 < found["low"] < 80 and 130 < found["high"] < 200
    assert look(np.full((3, 3, 3), np.nan))["high"] > 0


# ---- the graph


def test_measurements_agree_with_the_graph(graph):
    fast, slow = measure.vessels(graph), graph.vessels()
    assert len(fast["length"]) == len(slow)
    for a, b in (
        ("length", "length"),
        ("radius", "mean_radius"),
        ("volume", "volume"),
        ("tortuosity", "tortuosity"),
    ):
        np.testing.assert_allclose(np.sort(fast[a]), np.sort([v[b] for v in slow]))
    sizes = np.bincount(measure.parts(graph))
    assert len(sizes) == graph.n_parts and (np.diff(sizes) <= 0).all()


def test_parts_are_numbered_by_length(two_trees):
    graph = two_trees[1]
    first = measure.parts(graph)[graph.edges[:, 0]] == 0
    assert graph.edge_lengths[first].sum() == pytest.approx(graph.largest_part().total_length)


def test_closed_loop_and_empty_graph():
    ring = vascgraph.VesselGraph([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [1, 1, 1], [[0, 1], [1, 2], [2, 0]])
    v = measure.vessels(ring)
    assert len(v["length"]) == 1 and np.isinf(v["tortuosity"][0])
    empty = vascgraph.VesselGraph([], [], [])
    assert measure.drawing(empty, measure.vessels(empty), 1)["exact_fine"] == b""


def test_simplified_graph_keeps_its_shape(graph):
    v = measure.vessels(graph)
    edges, vessel = measure.simplify(graph.edges, graph.positions, v["link"], 12)
    assert len(edges) < 0.5 * len(graph.edges) and len(edges) == len(vessel)
    degree = np.bincount(edges.ravel(), minlength=graph.n_nodes)
    other = graph.degrees != 2
    np.testing.assert_array_equal(degree[other], graph.degrees[other])
    assert set(vessel) == set(v["link"])
    small = vascgraph.VesselGraph(graph.positions, graph.radii, edges)
    assert small.n_loops == graph.n_loops  # nodes without links count as parts on both sides


def test_drawing_holds_every_link(graph):
    d = measure.drawing(graph, measure.vessels(graph), 2.0)
    links = np.frombuffer(d["exact_fine"], "<f4").reshape(-1, 8)
    blocks = d["info"]["blocks"]
    assert len(links) == graph.n_edges == sum(b[1] for b in blocks["exact"])
    length = np.linalg.norm(links[:, :3] - links[:, 4:7], axis=1).sum()
    assert length == pytest.approx(2 * graph.total_length, rel=1e-5)
    assert sum(b[3] for b in blocks["exact"]) == len(d["exact_coarse"]) // 32
    assert sum(b[1] for b in blocks["smooth"]) == len(d["smooth_fine"]) // 32
    assert len(blocks["exact"]) == len(blocks["smooth"]) == len(d["info"]["tiles"])
    assert set(np.frombuffer(d["smooth_fine_ids"], "<u4")[::2]) == set(measure.vessels(graph)["link"])


def test_walls_arrive_in_tiles(graph):
    d = measure.drawing(graph, measure.vessels(graph), 1.0)
    for t in range(len(d["tiles"])):
        m = measure.tile_mesh(d, t, 0.8)
        points, triangles = np.frombuffer(m, "<u4", 2)
        assert len(m) == 24 + 16 * points + 12 * triangles
        if triangles:
            low, size = np.frombuffer(m, "<f4", 3, 8), np.frombuffer(m, "<f4", 1, 20)
            at = np.frombuffer(m, "<u2", 8 * points, 24).reshape(-1, 8)[:, :3] / 65535 * size + low
            assert np.frombuffer(m, "<u4", 3 * triangles, 24 + 16 * points).max() < points
            near = np.abs(at[:, None] - graph.positions[None]).max(2).min(1)
            assert near.max() < graph.radii.max() + 3


def test_tiles_fit_together_at_any_detail(graph):
    # the browser draws near tiles finer than far ones, and no slit may show between them
    d = measure.drawing(graph, measure.vessels(graph), 1.0)
    side, uses = d["cells"], {}
    details = itertools.cycle([0.3, 0.8, 2.0])
    for low in d["tiles"]:
        low = [v * side for v in low]
        m = d["shape"].mesh(low, [v + side for v in low], next(details))
        t = m["triangles"]
        place = [p.tobytes() for p in m["points"] + 0.0]
        for a, b in np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]).tolist():
            uses[place[a], place[b]] = uses.get((place[a], place[b]), 0) + 1
    assert len(uses) > 1000
    assert all(n == 1 and uses.get((b, a)) == 1 for (a, b), n in uses.items())


@pytest.mark.parametrize("seed", [8, 12, 24, 27, 64, 74])  # an end was once cut off in each of these
def test_coarse_tiles_keep_the_vessel_ends(graph, seed):
    moved = graph.positions + np.random.default_rng(seed).normal(0, 0.05, graph.positions.shape)
    g = vascgraph.VesselGraph(moved, graph.radii, graph.edges)
    d = measure.drawing(g, measure.vessels(g), 1.0)
    ends = []
    for detail in (0.4, 1.8):
        parts = []
        for low in d["tiles"]:
            low = [v * d["cells"] for v in low]
            m = d["shape"].mesh(low, [v + d["cells"] for v in low], detail)
            parts.append(m["points"][np.unique(m["triangles"])])
        points = np.concatenate(parts)
        ends.append(np.concatenate([points.min(0), points.max(0)]))
    assert abs(ends[0] - ends[1]).max() < 0.4 * graph.radii.max()


# ---- the whole way


def test_from_file_to_graph(page, tree_file, graph):
    page.post("/api/open", dict(path=str(tree_file)))
    s = page.wait()
    assert s["error"] is None and s["source"]["kind"] == "map" and s["source"]["size"] == [96, 96, 96]
    layer = page.get(f"/api/layer/{s['layers']['raw']}")
    bricks = page.post(
        f"/api/bricks/{s['layers']['raw']}", [[0, 0, 0, 0], [layer["dims"].__len__() - 1, 0, 0, 0]]
    )
    assert len(bricks) == 2 * 66**3
    r, plane = page.ask("GET", f"/api/slice/{s['layers']['raw']}?axis=x&index=40")
    assert len(plane) == int(r.headers["X-Rows"]) * int(r.headers["X-Columns"]) == 96 * 96
    page.post("/api/run", dict(kind="map"))
    s = page.wait()
    assert s["error"] is None and s["graph"]
    np.testing.assert_array_equal(page.server.session.graph.positions, graph.positions)
    about = page.get("/api/graph/info")
    assert (
        about["junctions"] == len(graph.junctions)
        and len(page.get("/api/graph/exact_fine")) == 32 * graph.n_edges
    )

    names = zipfile.ZipFile(io.BytesIO(page.get("/api/export/csv"))).namelist()
    assert names == ["tree_graph_nodes.csv", "tree_graph_edges.csv"]
    assert page.get("/api/export/vessels").count(b"\n") == about["vessels"] + 1
    r, data = page.ask("GET", "/api/export/npz")
    assert "tree_graph.npz" in r.headers["Content-Disposition"]
    assert page.ask("GET", "/api/export/exe")[0].status == 400

    # nodes at equal distances, and back
    page.post("/api/nodes", dict(spacing=2))
    assert page.wait()["error"] is None
    even = page.server.session.graph
    assert even.n_nodes < graph.n_nodes and page.get("/api/graph/info")["node_spacing"] == 2
    page.post("/api/look", dict(smooth=2))
    page.wait()
    assert page.get("/api/graph/info")["node_spacing"] == 2 and page.server.session.smooth == 2
    page.post("/api/nodes", dict(spacing=None))
    page.wait()
    np.testing.assert_array_equal(page.server.session.graph.positions, graph.positions)
    for bad in (0, "x", 1e9):
        assert page.ask("POST", "/api/nodes", dict(spacing=bad))[0].status == 400
    assert page.ask("GET", "/api/mesh/999/0/0.8")[0].status == 400

    # the saved graph opens again, on top of its volume
    f = tree_file.with_name("saved.npz")
    f.write_bytes(data)
    page.post("/api/open", dict(path=str(f)))
    s = page.wait()
    assert s["error"] is None and s["source"]["name"] == "tree.npy" and s["graph"]


def test_largest_part(page, two_trees):
    volume, both = two_trees
    session = page.server.session
    session.show(volume, both)
    page.wait()
    info = page.get("/api/graph/info")
    assert info["parts"] == info["parts_made"] == 2 and info["largest"] is False
    page.post("/api/nodes", dict(spacing=2))
    page.wait()
    page.post("/api/largest", dict(only=True))
    assert page.wait()["error"] is None
    info = page.get("/api/graph/info")
    assert (info["parts"], info["parts_made"], info["largest"], info["node_spacing"]) == (1, 2, True, 2)
    assert info["length_share"] == pytest.approx(both.largest_part().total_length / both.total_length)
    # the other choices leave this one as it is
    page.post("/api/look", dict(smooth=2))
    page.wait()
    page.post("/api/nodes", dict(spacing=None))
    page.wait()
    assert page.get("/api/graph/info")["largest"] and session.graph.n_parts == 1
    files = zipfile.ZipFile(io.BytesIO(page.get("/api/export/all")))
    assert "two_graph_as_made.npz" in files.namelist()
    text = files.read("how_this_was_made.txt").decode()
    assert "largest of 2 connected parts" in text and "graph = graph.largest_part()" in text
    page.post("/api/largest", dict(only=False))
    page.wait()
    np.testing.assert_array_equal(session.graph.positions, both.positions)
    assert page.ask("POST", "/api/largest", dict(only="yes"))[0].status == 400


def test_crop_keeps_places(page, tree_file):
    page.post("/api/open", dict(path=str(tree_file)))
    page.wait()
    page.post("/api/spacing", dict(spacing=[0.5, 0.5, 0.5], unit="mm"))
    assert page.wait()["source"]["spacing"] == [0.5, 0.5, 0.5]
    page.post("/api/run", dict(kind="map", crop=[[30, 96], [0, 96], [0, 96]]))
    s = page.wait()
    g = page.server.session.graph
    assert s["error"] is None and g.unit == "mm"
    assert 15 <= g.positions[:, 0].min() < 25 and g.positions[:, 0].max() > 40
    page.post("/api/open", dict(path=str(tree_file)))
    page.wait()
    assert page.ask("POST", "/api/run", dict(crop=[[5, 5], [0, 9], [0, 9]]))[0].status == 400


def test_raw_image_goes_through_segmentation(page, tree, tmp_path, monkeypatch):
    f = tmp_path / "scan.npy"
    np.save(f, (tree[0] * 100 + np.random.default_rng(0).normal(50, 5, tree[0].shape)).astype("f4"))
    asked = []

    def segment(volume, *, spacing, unit, progress, **how):
        asked.append(how)
        progress("segment", 1, 2)
        return vascgraph.Volume((volume.data > 100).astype("u1"), spacing, unit, volume.name)

    monkeypatch.setattr("vascgraph.segmentation.segment", segment)
    page.post("/api/open", dict(path=str(f)))
    assert page.wait()["source"]["kind"] == "raw"
    order = dict(
        kind="raw", model="vesselsim", vessels="dark", probability=0.4, crop=[[0, 96], [0, 96], [10, 96]]
    )
    page.post("/api/run", order)
    s = page.wait()
    assert s["error"] is None and s["graph"] and set(s["layers"]) == {"raw", "map"}
    assert asked == [dict(model="vesselsim", vessels="dark", threshold=0.4, scales=(1,))]
    page.post("/api/run", dict(order, accuracy=False))  # the vessel map is used again
    assert page.wait()["graph"] != s["graph"] and len(asked) == 1
    head = gzip.decompress(page.get("/api/export/map"))[:352]
    assert struct.unpack_from("<f", head, 324)[0] == 10  # the crop keeps its place


def test_mask(page, tree, tmp_path, monkeypatch):
    f, m = tmp_path / "scan.npy", tmp_path / "brain.raw"
    scan = (tree[0] * 100 + np.random.default_rng(0).normal(50, 5, tree[0].shape)).astype("f4")
    np.save(f, scan)
    half = np.zeros(scan.shape, "u1")
    half[:, :, 48:] = 1
    m.write_bytes(half.tobytes())
    assert page.ask("POST", "/api/mask", dict(path=str(m)))[0].status == 400  # no volume yet
    asked = []

    def segment(volume, *, spacing, unit, progress, mask=None, **how):
        asked.append(mask)
        keep = True if mask is None else mask
        return vascgraph.Volume(((volume.data > 100) & keep).astype("u1"), spacing, unit, volume.name)

    monkeypatch.setattr("vascgraph.segmentation.segment", segment)
    page.post("/api/open", dict(path=str(f)))
    first = page.wait()
    page.post("/api/mask", dict(path=str(m)))
    s = page.wait()
    assert (
        s["error"] is None
        and s["source"]["mask"]["name"] == "brain.raw"
        and s["source"]["mask"]["part"] == 0.5
    )
    assert s["layers"]["raw"] != first["layers"]["raw"] and s["source"]["kind"] == "raw"
    _, plane = page.ask("GET", f"/api/slice/{s['layers']['raw']}?axis=z&index=40")
    plane = np.frombuffer(plane, "u1").reshape(96, 96)
    assert not plane[:, :48].any() and plane[:, 48:].any()

    page.post("/api/run", dict(kind="raw", crop=[[40, 96], [0, 96], [0, 96]]))
    assert page.wait()["error"] is None
    assert asked[0].shape == (96, 96, 56) and page.server.session.graph.positions[:, 0].min() > 46
    held = share.method(page.server.session)
    assert "brain.raw" in held and "inside = vascgraph.read_mask(mask, volume" in held
    code = held.split("The same in Python:")[1]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(vascgraph, "segment", lambda v, unit, spacing, mask, **k: segment(
        vascgraph.Volume(v), spacing=spacing, unit=unit, progress=None, mask=mask))  # fmt: skip
    names = dict(vascgraph=vascgraph)
    exec(code, names)  # noqa: S102
    assert names["graph"].n_nodes == page.server.session.graph.n_nodes

    page.post("/api/mask", dict(grow=5))
    s = page.wait()
    assert s["source"]["mask"]["part"] == pytest.approx(53 / 96) and s["graph"] is None
    page.post("/api/spacing", dict(spacing=[0.5, 0.5, 0.5], unit="mm"))
    s = page.wait()
    assert s["error"] is None and s["source"]["mask"]["part"] == pytest.approx(58 / 96)
    page.post("/api/run", dict(kind="raw", crop=[[0, 20], [0, 96], [0, 96]]))
    assert "outside the mask" in page.wait()["error"]
    assert page.ask("POST", "/api/mask", dict(grow=-1))[0].status == 400
    small = tmp_path / "small.npy"
    np.save(small, half[:50])
    page.post("/api/mask", dict(path=str(small)))
    s = page.wait()
    assert "96 x 96 x 50" in s["error"] and s["source"]["mask"]["name"] == "brain.raw"  # the first mask stays
    page.post("/api/mask")
    s = page.wait()
    assert "mask" not in s["source"] and s["source"]["spacing"] == [0.5, 0.5, 0.5]
    assert page.ask("POST", "/api/mask", dict(grow=1))[0].status == 400


def test_mask_from_python(tree):
    half = np.zeros(tree[0].shape, bool)
    half[:, :, 48:] = True
    w = vascgraph.view(tree[0], mask=half, mask_grow=2, browser=False)
    try:
        w._server.session.wait()
        assert w._server.session.error is None and w._server.session.source["mask"]["grow"] == 2
    finally:
        w.close()


def test_share_and_save_everything(page, tree_file):
    page.post("/api/open", dict(path=str(tree_file)))
    page.wait()
    assert page.ask("POST", "/api/share", {})[0].status == 400  # nothing to share yet
    page.post("/api/run", dict(kind="map", crop=[[0, 96], [10, 96], [0, 96]]))
    page.wait()
    r, data = page.ask("POST", "/api/share", dict(title="A </script><b>", notes="note"))
    assert r.status == 200 and "tree.html" in r.headers["Content-Disposition"]
    text = data.decode()
    assert "static/" not in text and "A </script>" not in text
    held = {
        k: gzip.decompress(base64.b64decode(v))
        for k, v in re.findall(r'<script type="text/plain" data-name="([^"]+)">([^<]*)</script>', text)
    }
    assert json.loads(held["shared"])["title"] == "A </script><b>"
    assert "vascgraph.extract(part" in json.loads(held["shared"])["method"]
    layer = json.loads(held["layer/1"])
    assert layer["dims"][0] == [96, 86, 96] and layer["origin"] == [0, 10, 0]
    assert len(held["level/1/0"]) == 96 * 86 * 96
    assert held["graph/smooth_fine"] == page.get("/api/graph/smooth_fine")
    assert any(k.startswith("mesh/") for k in held)
    program = text.split('<script type="module">')[-1]
    assert not re.search(r"(?m)^(import|export)\b", program)

    names = zipfile.ZipFile(io.BytesIO(page.get("/api/export/all"))).namelist()
    assert {
        "tree_graph.npz",
        "tree_vessels.csv",
        "tree_surface.glb",
        "tree.html",
        "how_this_was_made.txt",
    } <= set(names)


def test_large_images_are_shared_at_a_lower_resolution(page, tree_file, monkeypatch):
    monkeypatch.setattr("vascgraph.web.share._MAP", 60**3)
    page.post("/api/open", dict(path=str(tree_file)))
    page.wait()
    page.post("/api/run", dict(kind="map"))
    page.wait()
    about, levels = share._small(page.server.session, "raw", 60**3)
    assert (
        list(about["dims"][0]) == [48, 48, 48]
        and about["side"] == [2, 2, 2]
        and about["origin"] == [0.5, 0.5, 0.5]
    )
    assert about["factors"] == [[1, 1, 1]] and levels[0].shape == (48, 48, 48)


def test_uploads(page, tree, tmp_path):
    data = tree[0].astype("u1")
    r, _ = page.ask("POST", "/api/upload?batch=a1&name=tree.raw", data.tobytes(), raw=True)
    assert r.status == 200
    page.post("/api/open", dict(batch="a1"))
    assert page.wait()["choice"]["option"] == "raw"
    page.post("/api/open", dict(batch="a1", shape=[96, 96, 96], dtype="uint8"))
    assert page.wait()["source"]["size"] == [96, 96, 96]

    import tifffile

    for i in range(6):  # a folder with one image per slice
        b = io.BytesIO()
        tifffile.imwrite(b, data[i + 20])
        page.ask("POST", f"/api/upload?batch=b2&name=stack/s{i}.tif", b.getvalue(), raw=True)
    page.post("/api/open", dict(batch="b2"))
    s = page.wait()
    assert s["error"] is None and s["source"]["size"] == [96, 96, 6]

    page.ask("POST", f"/api/upload?batch=c3&name={urllib.parse.quote('../../../out.npy')}", b"x", raw=True)
    assert not list(tmp_path.parent.rglob("out.npy"))
    assert page.ask("POST", "/api/upload?batch=..&name=x", b"x", raw=True)[0].status == 400


def test_choices_errors_and_stop(page, tree, tmp_path, monkeypatch):
    import h5py

    f = tmp_path / "two.h5"
    with h5py.File(f, "w") as h:
        h["a"], h["b"] = tree[0].astype("u1"), tree[0].astype("u1")
    page.post("/api/open", dict(path=str(f)))
    choice = page.wait()["choice"]
    page.post("/api/open", dict(path=str(f), **{choice["option"]: 1}))
    assert page.wait()["source"]["size"] == [96, 96, 96]

    bad = tmp_path / "bad.nii"
    bad.write_bytes(b"nothing")
    page.post("/api/open", dict(path=str(bad)))
    s = page.wait()
    assert "bad.nii" in s["error"] and s["source"]["name"] == "two.h5"  # what was open stays open

    def slow(*a, progress, **k):
        while True:
            progress("x", 0, 1)
            time.sleep(0.01)

    monkeypatch.setattr("vascgraph.extraction.extract", slow)
    page.post("/api/run", dict(kind="map"))
    assert page.ask("POST", "/api/run", dict(kind="map"))[0].status == 409
    page.post("/api/stop")
    assert page.wait()["error"] == "Stopped."


def test_list_of_files(page, tree_file):
    here = page.get(f"/api/list?path={urllib.parse.quote(str(tree_file.parent))}")
    assert [f["name"] for f in here["files"]] == ["tree.npy"] and here["up"]


def test_from_python(tree, graph):
    w = vascgraph.view(tree[0], graph, browser=False)
    try:
        w._server.session.wait()
        assert w._server.session.error is None and w.graph is graph
        folder = w._server.session.folder
    finally:
        w.close()
    import os

    assert not os.path.exists(folder)


def test_in_a_container():
    """Listening on all addresses, as in a container, still needs the key and prints an address that works."""
    server = Server(host="0.0.0.0")
    server.start()
    page = Page(server)
    try:
        assert server.address.startswith(f"http://127.0.0.1:{server.server_port}/")
        assert page.ask("GET", "/api/state", key=False)[0].status == 403
        assert page.ask("GET", "/api/state", headers={"Host": "example.org"})[0].status == 403
        assert page.get("/api/state")["busy"] in (None, False, "", {})
    finally:
        server.close()


@pytest.mark.skipif(os.name == "nt", reason="Windows has no SIGTERM")
def test_closes_when_told_to():
    p = subprocess.Popen(
        [sys.executable, "-m", "vascgraph", "app", "--no-browser"], stdout=subprocess.PIPE, text=True
    )
    assert "http://127.0.0.1:" in p.stdout.readline()
    p.stdout.readline()
    p.terminate()
    assert p.wait(20) == 0


def test_sources_and_sinks(page, two_trees, tmp_path):
    made = two_trees[1]
    s = page.server.session
    s.show(graph=made)
    assert page.wait()["flow"] is None
    assert page.ask("GET", "/api/flow/info")[0].status == 400
    nodes = np.frombuffer(page.get("/api/graph/end_nodes"), "<u4").reshape(-1, 2)
    assert nodes[:, 0].tolist() == made.ends.tolist()
    found = page.get("/api/openings?vessels=arteries")
    assert {o["node"] for o in found} <= set(made.ends.tolist())
    sources = [o["node"] for o in found if o["role"] == "source"]
    sinks = [o["node"] for o in found if o["role"] == "sink"]
    assert page.ask("POST", "/api/direct", dict(sources=sources, sinks=sources))[0].status == 400
    notes = [dict(node=n, reason="wide", confidence="high") for n in sources]
    page.post("/api/direct", dict(sources=sources, sinks=sinks, notes=notes))
    first = page.wait()
    info = page.get("/api/flow/info")
    assert first["error"] is None and first["flow"] and info["sources"] == len(sources)
    assert {(m["node"], m["role"]) for m in info["marks"]} == {(n, "source") for n in sources} | {
        (n, "sink") for n in sinks
    }
    levels = np.frombuffer(page.get("/api/flow/levels"), "<u4")
    assert len(levels) == len(s.vessels["length"]) and levels.max() == info["levels"]
    assert (levels[s.vessels["link"]] == s.flow.levels).all()
    many = sum(len(page.get(f"/api/flow/{k}")) for k in ("arrow_levels", "estimate_levels")) // 4
    assert len(page.get("/api/flow/arrows")) + len(page.get("/api/flow/estimates")) == many * 32

    # the marks stay when the nodes change, and the files follow
    page.post("/api/nodes", dict(spacing=2))
    assert page.wait()["flow"] != first["flow"]
    assert np.allclose(s.flow.positions[s.flow.sources], made.positions[sorted(sources)])
    # the saved file holds everything, and opens again with it
    file = tmp_path / "saved.npz"
    file.write_bytes(page.get("/api/export/npz"))
    back = vascgraph.load(file)
    assert back.sources == s.flow.sources and (back.levels == s.flow.levels).all()
    noted = {(o["node"], o["role"], o["reason"]) for o in back.info["openings"]}
    assert noted == {(n, "source", "wide") for n in back.sources}
    other = Server()
    try:
        other.session.open(file)
        other.session.wait()
        marks = other.session.flow_drawing["info"]["marks"]
        assert other.session.error is None and marks[0]["why"] == "wide" and marks[0]["confidence"] == "high"
        assert (other.session.flow.edges == back.edges).all()
    finally:
        other.server_close()
        other.session.close()
    table = page.get("/api/export/vessels").decode().splitlines()
    assert table[0].endswith("tortuosity,links,from,to,level,carries,certain,flow")
    held = zipfile.ZipFile(io.BytesIO(page.get("/api/export/csv")))
    edges = next(n for n in held.namelist() if n.endswith("edges.csv"))
    assert held.read(edges).decode().startswith("from,to,")
    method = share.method(s)
    code = method.split("The same in Python:\n\n")[1] if "The same in Python" in method else ""
    assert f"directed(sources={s.flow.sources}" in code and "Sinks, where blood leaves" in method
    text = share.page(s).decode()
    assert 'data-name="flow/info"' in text and 'data-name="flow/levels"' in text

    # marks set on the changed graph go back to the same places of the original one
    end = int(s.graph.ends[-1])
    place = s.graph.positions[end]
    page.post("/api/direct", dict(sources=[end], sinks=[]))
    page.wait()
    page.post("/api/nodes", dict(spacing=None))
    page.wait()
    assert np.allclose(s.flow.positions[s.flow.sources], place)
    page.post("/api/direct", dict(sources=[], sinks=[]))
    assert page.wait()["flow"] is None and s.graph.sources == []


def test_lost_marks_are_told(page, two_trees):
    made = two_trees[1]
    page.server.session.show(graph=made.directed(made.ends))
    assert page.wait()["flow"]
    page.post("/api/largest", dict(only=True))
    assert any("not in the largest part" in t for t in page.wait()["notes"])


# ---- changes by hand


def follow_edits(page):
    return page.get("/api/state")["edits"]


def test_smaller_copies_follow_a_change():
    rng = np.random.default_rng(3)
    a = (rng.random((70, 131, 200)) > 0.7).astype("u1")
    p = Pyramid(a, (1, 1, 2), threshold=0)
    for box in ((slice(3, 9), slice(60, 70), slice(5, 6)), (slice(60, 70), slice(100, 131), slice(120, 200))):
        a[box] = rng.random(a[box].shape) > 0.2 if box[0].start == 3 else 0
        p.update(box)
    q = Pyramid(a, (1, 1, 2), threshold=0)
    for one, two in zip(p.levels[1:], q.levels[1:]):
        np.testing.assert_array_equal(one, two)
    for one, two in zip(p.maxima, q.maxima):
        np.testing.assert_array_equal(one, two)


def test_changing_the_vessel_map(page, tree, tree_file):
    page.post("/api/open", dict(path=str(tree_file)))
    page.wait()
    page.post("/api/spacing", dict(spacing=[2, 2, 2], unit="um"))
    page.wait()
    page.post("/api/edit/map/start", dict(how="copy"))
    state = page.wait()
    layer = state["layers"]["map"]
    whole = tree[0].astype("u1")
    plane = lambda z: (
        np.frombuffer(page.get(f"/api/slice/{layer}?axis=z&index={z}"), "u1").reshape(whole.shape[1:]) > 0
    )
    np.testing.assert_array_equal(plane(30), whole[30] > 0)
    # the page counts in voxels here, and the change is in micrometres
    got = json.loads(
        page.post("/api/edit/map/paint", dict(points=[[2, 3, 30], [9, 3, 30]], radius=1.5, flat="z"))
    )
    want = vascgraph.paint(vascgraph.Volume(whole, (2, 2, 2)), [(4, 6, 60), (18, 6, 60)], 3, flat="z").data
    np.testing.assert_array_equal(plane(30), want[30] > 0)
    np.testing.assert_array_equal(plane(29), whole[29] > 0)
    assert got["box"][2::3] == [30, 31] and got["edits"]["map"] == dict(count=1, undo=1, redo=0, start="copy")
    spot = np.argwhere(whole)[0][::-1].tolist()
    page.post("/api/edit/map/remove-piece", dict(at=spot))
    assert page.server.session.layers["map"][1].volume.data.sum() < want.sum()
    page.post("/api/edit/map/undo")
    np.testing.assert_array_equal(page.server.session.layers["map"][1].volume.data, want)
    page.post("/api/edit/map/undo")
    np.testing.assert_array_equal(page.server.session.layers["map"][1].volume.data, whole)
    assert page.ask("POST", "/api/edit/map/undo", {})[0].status == 400
    page.post("/api/edit/map/redo")
    # the file that is open was not touched, and the graph can be made from the changed map
    np.testing.assert_array_equal(np.load(tree_file), whole)
    page.post("/api/run", dict(kind="map", use_map=True))
    page.wait()
    made = page.server.session.graph
    assert len(made.info["map_edits"]["edits"]) == 1 and made.info["spacing"]
    again = vascgraph.edit(
        vascgraph.Volume(whole, (2, 2, 2), "um"), json.loads(page.get("/api/export/edits"))
    )
    np.testing.assert_array_equal(again.data, want)
    with zipfile.ZipFile(io.BytesIO(page.get("/api/export/all"))) as z:
        text = z.read("how_this_was_made.txt").decode()
        assert "tree_edits.json" in z.namelist() and "vascgraph.edit(vessels, 'tree_edits.json')" in text


def test_an_empty_map_and_one_from_a_file(page, tree, tree_file, tmp_path):
    raw = tmp_path / "raw.npy"
    np.save(raw, (tree[0] * 90.0 + np.random.default_rng(0).normal(20, 5, tree[0].shape)).astype("f4"))
    page.post("/api/open", dict(path=str(raw)))
    page.wait()
    assert page.ask("POST", "/api/edit/map/paint", dict(points=[[1, 1, 1]], radius=1))[0].status == 400
    page.post("/api/edit/map/start", dict(how="empty"))
    page.wait()
    page.post("/api/run", dict(kind="raw", use_map=True))
    assert "empty" in page.wait()["error"]
    page.post("/api/edit/map/paint", dict(points=[[5, 20, 20], [40, 20, 20]], radius=3))
    page.post("/api/run", dict(kind="raw", use_map=True))
    assert not page.wait()["error"] and len(page.server.session.graph.ends) == 2
    page.post("/api/edit/map/start", dict(how="file", path=str(tree_file)))
    page.wait()
    np.testing.assert_array_equal(page.server.session.layers["map"][1].volume.data, tree[0])
    small = tmp_path / "small.npy"
    np.save(small, np.ones((4, 4, 4), "u1"))
    page.post("/api/edit/map/start", dict(how="file", path=str(small)))
    assert "4 x 4 x 4" in page.wait()["error"]


def test_rays_find_the_vessels(page):
    data = np.zeros((40, 40, 40), "u1")
    data[:, 10:17, 18:23] = 1
    session = page.server.session
    session.show(vascgraph.Volume(data, (1, 1, 1), "um"))
    layer = page.wait()["layers"]["raw"]
    ask = lambda rays, reach, high=(1e9,) * 3: json.loads(
        page.post(f"/api/rays/{layer}", dict(rays=rays, low=[-1e9] * 3, high=high, reach=reach))
    )
    down = [20, -50, 7, 0, 1, 0]
    hit, miss = ask([down, [5, -50, 7, 0, 1, 0]], 100)
    assert miss is None and hit["at"] == pytest.approx([20, 13, 7], abs=0.6)
    assert ask([down], 1)[0]["at"][1] == pytest.approx(10.5, abs=0.6)
    assert ask([down], 1, (1e9, 9, 1e9)) == [None]  # the crop hides it


def test_changing_the_graph(page, graph):
    session = page.server.session
    longest = max(range(len(graph.vessels())), key=lambda i: graph.vessels()[i]["length"])
    session.show(graph=graph)
    page.wait()
    lengths = np.frombuffer(page.get("/api/graph/vessels"), "f4").reshape(-1, 4)[:, 0]
    longest = int(lengths.argmax())
    page.post("/api/edit/graph/remove", dict(vessels=[longest]))
    assert page.wait()["error"] is None
    assert session.graph.total_length == pytest.approx(graph.total_length - lengths[longest], rel=1e-5)
    page.post("/api/edit/graph/undo")
    assert page.wait()["edits"]["graph"] == dict(count=0, undo=0, redo=1)
    assert session.graph.n_edges == graph.n_edges
    page.post("/api/edit/graph/redo")
    page.wait()
    end = int(session.graph.ends[0])
    k = session.scale()
    there = ((session.graph.positions[end] + [4, 3, 9]) * k).tolist()
    order = dict(points=[dict(node=end), there], radius=1.5)
    line = np.array(json.loads(page.post("/api/edit/graph/trace", order)))
    np.testing.assert_allclose(line[-1, :3], there)
    before = session.graph.n_nodes
    page.post("/api/edit/graph/add", order)
    assert page.wait()["edits"]["graph"]["count"] == 2 and session.graph.n_nodes == before + len(line) - 1
    np.testing.assert_allclose(session.graph.radii[-1], 1.5)
    again = vascgraph.edit(graph, json.loads(page.get("/api/export/edits")))
    np.testing.assert_allclose(again.positions, session.graph.positions)
    for bad in (dict(points=[dict(node=10**9), there]), dict(points=[dict(node=end)])):
        page.ask("POST", "/api/edit/graph/add", bad)
        page.wait()
    assert session.graph.n_nodes == before + len(line) - 1


@pytest.mark.parametrize("step", [0.5, 1, 4, 1000])
def test_the_right_vessel_goes_when_other_nodes_are_shown(page, two_trees, step):
    volume, whole = two_trees
    session = page.server.session
    session.show(volume, whole)
    page.wait()
    page.post("/api/largest", dict(only=True))
    page.wait()
    page.post("/api/nodes", dict(spacing=step))
    page.wait()
    shown = session.graph
    lengths = session.vessels["length"].copy()
    for v in range(len(lengths)):
        rows = shown.edges[session.vessels["link"] == v]
        ends = shown.positions[np.unique(rows)[shown.degrees[np.unique(rows)] != 2]]
        page.post("/api/edit/graph/remove", dict(vessels=[v]))
        assert page.wait()["error"] is None
        gone = [w for w in whole.vessels() if not _has(session.made, whole, w)]
        assert len(gone) == 1
        for p in ends:
            assert np.linalg.norm(whole.positions[gone[0]["nodes"][[0, -1]]] - p, axis=1).min() < 1e-6
        page.post("/api/edit/graph/undo")
        page.wait()
        assert session.about["node_spacing"] == step and session.about["largest"]


def _has(graph, whole, vessel):
    n = vessel["nodes"]
    middle = whole.positions[n[len(n) // 2 - 1 : len(n) // 2 + 1]].mean(0)
    a, b = (graph.positions[graph.edges[:, i]] for i in (0, 1))
    return np.linalg.norm((a + b) / 2 - middle, axis=1).min() < 1e-9


def test_directions_follow_changes_of_the_graph(page, graph):
    session = page.server.session
    session.show(graph=graph)
    page.wait()
    ends = graph.ends.tolist()
    page.post("/api/direct", dict(sources=ends[:1], sinks=ends[1:]))
    page.wait()
    link = session.vessels["link"]
    vessel = int(link[(graph.edges == ends[-1]).any(1)][0])
    page.post("/api/edit/graph/remove", dict(vessels=[vessel]))
    state = page.wait()
    assert state["flow"] and any("source" in n for n in state["notes"])
    assert session.flow.n_nodes == session.graph.n_nodes and len(session.flow.sinks) == len(ends) - 2
    page.post("/api/edit/graph/undo")
    page.wait()
    assert session.flow.sinks == sorted(ends[1:]) and session.flow.sources == ends[:1]
    assert b"vascgraph.edit" not in page.post("/api/share", dict(image=False))


def test_making_the_graph_again_can_be_undone(page, tree_file):
    session = page.server.session
    page.post("/api/open", dict(path=str(tree_file)))
    page.wait()
    page.post("/api/run", dict(kind="map"))
    page.wait()
    page.post("/api/edit/graph/remove", dict(vessels=[0]))
    made = page.wait()["made"]
    changed = session.graph
    page.post("/api/run", dict(kind="map"))
    state = page.wait()
    assert state["made"] != made and state["edits"]["graph"]["count"] == 0
    page.post("/api/edit/graph/undo")
    assert page.wait()["edits"]["graph"]["count"] == 1 and session.graph.n_edges == changed.n_edges


def test_changing_vessels_that_a_model_found(page, tree, tree_file, monkeypatch):
    from vascgraph import segmentation

    calls = []

    def found(volume, *, spacing, unit, progress=None, **how):
        calls.append(volume.data.shape)
        return vascgraph.Volume((volume.data > 0).astype("u1"), spacing, unit)

    monkeypatch.setattr(segmentation, "segment", found)
    page.post("/api/open", dict(path=str(tree_file)))
    page.wait()
    z, y, x = tree[0].shape
    order = dict(kind="raw", crop=[[10, x], [0, y], [5, z]])
    page.post("/api/run", order)
    state = page.wait()
    assert not state["error"] and state["edits"]["map"]["start"] == "segment"
    page.post("/api/edit/map/paint", dict(points=[[15, 20, 25]], radius=2))
    data = page.server.session.layers["map"][1].volume.data
    assert data.shape == (z - 5, y, x - 10) and data[20, 20, 5] == 1  # places count from the whole volume
    page.post("/api/run", dict(order, use_map=True))
    page.wait()
    info = page.server.session.graph.info
    assert len(calls) == 1 and info["segmentation"]["model"] == "vesselfm"
    assert info["map_edits"]["edits"][0]["points"] == [[5, 20, 20]]
    assert page.server.session.graph.positions[:, 0].min() > 9
    again = vascgraph.edit(tree[0][5:, :, 10:], json.loads(page.get("/api/export/edits")))
    np.testing.assert_array_equal(again.data, data)
    page.post("/api/run", order)  # find them again: the changes go
    assert page.wait()["edits"]["map"]["count"] == 0 and len(calls) == 2


def test_side_on_top(page, tree_file, tmp_path):
    """The first slice of a microscope is on top, and another choice goes with the page and the saved graph."""
    assert page.ask("POST", "/api/top", {"top": "z+"})[0].status == 400  # nothing is open
    page.post("/api/open", {"path": str(tree_file)})
    assert page.wait()["source"]["top"] == "z-"
    page.post("/api/run", {"kind": "map"})
    page.wait()
    plain = page.get("/api/export/npz")
    assert page.ask("POST", "/api/top", {"top": "up"})[0].status == 400
    page.post("/api/top", {"top": "x+"})
    assert page.wait()["source"]["top"] == "x+"
    held = re.search(r'data-name="state">([^<]*)<', share.page(page.server.session).decode())[1]
    assert json.loads(gzip.decompress(base64.b64decode(held)))["source"]["top"] == "x+"
    turned = page.get("/api/export/npz")
    for name, data, top in (("a.npz", turned, "x+"), ("b.npz", plain, "z-")):
        (tmp_path / name).write_bytes(data)
        w = vascgraph.view(graph=tmp_path / name, browser=False)
        try:
            w._server.session.wait()
            assert w._server.session.state()["source"]["top"] == top
        finally:
            w.close()
