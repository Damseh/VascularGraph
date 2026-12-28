import hashlib
import os

import numpy as np
import pytest

import vascgraph
from vascgraph import segmentation as sg
from vascgraph.__main__ import main

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")


@pytest.fixture
def simple(monkeypatch):
    """Stand in for the trained network: brighter than halfway is vessel. Needs no download."""
    seen = []

    class Net(torch.nn.Module):
        def forward(self, x):
            seen.append(tuple(x.shape))
            return (x - 0.5) * 40

    monkeypatch.setattr(sg, "_load", lambda path: Net())
    monkeypatch.setattr(sg, "download_weights", lambda *a: None)
    return seen


def raw(mask, low=100, high=900, noise=20):
    return (np.where(mask, high, low) + np.random.default_rng(0).normal(0, noise, mask.shape)).astype("i2")


def overlap(a, b):
    a, b = a > 0, b > 0
    return 2 * (a & b).sum() / (a.sum() + b.sum())


@pytest.mark.parametrize("shape", [(20, 40, 60), (130, 50, 135), (200, 129, 128)])
def test_blocks_join_up(simple, shape):
    truth = np.zeros(shape, bool)
    truth[:, 10:18, 20:30] = truth[:, 30:42, :] = truth[4:12, :, 5:12] = truth[8:15, 25:33, :] = True
    out = vascgraph.segment(raw(truth), min_size=0)
    np.testing.assert_array_equal(out.data > 0, truth)
    assert all(s == (1, 1, 128, 128, 128) for s in simple)


def test_tree_to_graph(simple, tree, graph):
    found = vascgraph.segment(raw(tree[0] > 0), spacing=(1, 1, 1), unit="um")
    g = vascgraph.extract(found)
    np.testing.assert_array_equal(g.positions, graph.positions)
    assert g.unit == "um" and "vesselFM" in g.info["source"]


def test_dark_vessels(simple, tree):
    dark = 1000 - raw(tree[0] > 0)
    assert overlap(vascgraph.segment(dark, vessels="dark").data, tree[0]) == 1


def test_scales(simple, make_tube):
    t = make_tube(9, 65)
    found = vascgraph.segment(raw(t), scales=(1, 0.5))
    assert found.data.shape == t.shape and overlap(found.data, t) > 0.93


def test_unequal_spacing_keeps_positions(simple, make_tube):
    t = make_tube(8, 64)
    found = vascgraph.segment(raw(t[::4]), spacing=(0.5, 0.5, 2), unit="um", min_size=0)
    assert found.spacing == (0.5, 0.5, 0.5) and found.data.shape == (61, 64, 64)
    assert overlap(found.data, t[:61]) > 0.9
    middle = [np.argwhere(a).mean(0) for a in (found.data, t[:61])]
    np.testing.assert_allclose(*middle, atol=0.3)


def test_small_pieces_go(simple):
    t = np.zeros((40, 40, 40), bool)
    t[10:20, 10:20, 5:35] = t[30:33, 30:33, 30:33] = True
    assert vascgraph.segment(raw(t)).data.sum() == 3000
    assert vascgraph.segment(raw(t), min_size=0).data.sum() == 3027


def test_progress(simple):
    steps = []
    t = np.zeros((20, 20, 200), bool)
    t[8:12, 8:12] = True
    vascgraph.segment(raw(t), progress=lambda *a: steps.append(a))
    assert steps == [("segment", 1, 2), ("segment", 2, 2)]


def test_mask_removes_what_is_outside(simple, make_tube):
    vessel, scalp = np.zeros((60, 300, 300), bool), np.zeros((60, 300, 300), bool)
    vessel[25:33, 40:48, 30:120] = True
    scalp[:, 200:290, :] = True
    scan = raw(vessel) + 4000 * scalp.astype("i2")  # much brighter than any vessel
    mask = np.zeros(scan.shape, "u1")
    mask[5:55, 20:100, 10:150] = 3
    # without the mask, the scalp sets the brightness limits and the vessel is lost
    assert not vascgraph.segment(scan).data[vessel].any()
    everything = len(simple)
    steps = []
    found = vascgraph.segment(scan, mask=mask, progress=lambda *a: steps.append(a))
    np.testing.assert_array_equal(found.data > 0, vessel)
    assert len(simple) - everything == 4 < everything and steps[-1] == ("segment", 4, 4)
    both = vascgraph.segment(scan, mask=mask, scales=(1, 0.5))
    assert overlap(both.data, vessel) > 0.9 and not both.data[mask == 0].any()


def test_mask_on_unequal_voxels(simple, make_tube):
    t = make_tube(8, 64)
    mask = np.zeros((16, 64, 64), "u1")
    mask[:, :, :32] = 1
    found = vascgraph.segment(raw(t[::4]), mask=mask, spacing=(0.5, 0.5, 2), min_size=0).data
    assert (
        found.shape == (61, 64, 64)
        and not found[:, :, 32:].any()
        and overlap(found[:, :, :32], t[:61, :, :32]) > 0.9
    )


def test_wrong_input(simple):
    x = raw(np.eye(20, dtype=bool)[None].repeat(20, 0))
    for bad in (
        dict(model="sam"),
        dict(vessels="grey"),
        dict(threshold=2),
        dict(overlap=1),
        dict(scales=()),
        dict(grid=0),
        dict(clip=(99, 1)),
    ):
        with pytest.raises(ValueError):
            vascgraph.segment(x, **bad)
    with pytest.raises(ValueError, match="same value"):
        vascgraph.segment(np.ones((9, 9, 9)))
    with pytest.warns(UserWarning, match="segmented already"):
        vascgraph.segment((x > 500).astype("u1"))
    with pytest.warns(UserWarning, match="no vessels"):
        vascgraph.segment(x, min_size=10**6)


def test_save_volume(tmp_path):
    v = vascgraph.Volume(np.arange(60, dtype="f4").reshape(3, 4, 5), (0.5, 0.6, 2), "um")
    for name in ("a.nii", "a.nii.gz"):
        back = vascgraph.read_volume(vascgraph.save_volume(v, tmp_path / name))
        np.testing.assert_array_equal(back.data, v.data)
        assert back.spacing == v.spacing and back.unit == "um"


def test_command_line(simple, tree, tmp_path, capsys):
    v = vascgraph.Volume(raw(tree[0] > 0), (2, 2, 2), "um")
    f, out, found = (str(tmp_path / n) for n in ("raw.nii.gz", "g.csv", "found.nii.gz"))
    vascgraph.save_volume(v, f)
    assert main([f, out, "--segment", "vesselsim", "--save-vessels", found]) == 0
    assert (tmp_path / "g_nodes.csv").read_text().startswith("id,x_um")
    np.testing.assert_array_equal(vascgraph.read_volume(found).data > 0, tree[0] > 0)
    half = np.zeros(tree[0].shape, "u1")
    half[:, :, 48:] = 1
    mask = str(vascgraph.save_volume(vascgraph.Volume(half, (2, 2, 2), "um"), tmp_path / "mask.nii"))
    args = [f, out, "--segment", "vesselsim", "--mask", mask, "--save-vessels", found]
    assert main(args) == 0
    np.testing.assert_array_equal(vascgraph.read_volume(found).data > 0, (tree[0] > 0) & (half > 0))
    assert main([*args, "--mask-grow", "20"]) == 0  # 10 voxels of side 2
    assert np.flatnonzero(vascgraph.read_volume(found).data.any((0, 1)))[0] == 38
    with pytest.raises(SystemExit):
        main([f, out, "--dark"])


def test_download(monkeypatch, tmp_path):
    source = tmp_path / "w.pt"
    source.write_bytes(b"weights")
    monkeypatch.setenv("VASCGRAPH_CACHE", str(tmp_path / "cache"))

    def model(digest):
        m = sg.Model("Test", source.as_uri(), digest, 1, 32, (1, 99), "free", "none")
        monkeypatch.setitem(sg.MODELS, "test", m)

    model("0" * 64)
    with pytest.warns(UserWarning, match="Licence: free"), pytest.raises(OSError, match="damaged"):
        vascgraph.download_weights("test")
    assert not list((tmp_path / "cache").iterdir())
    model(hashlib.sha256(b"weights").hexdigest())
    with pytest.warns(UserWarning, match="downloading"):
        path = vascgraph.download_weights("test")
    source.unlink()
    assert vascgraph.download_weights("test") == path and path.read_bytes() == b"weights"


@pytest.mark.weights
@pytest.mark.skipif(
    not os.environ.get("VASCGRAPH_TEST_WEIGHTS"), reason="set VASCGRAPH_TEST_WEIGHTS=1 to download the models"
)
@pytest.mark.parametrize("model", list(sg.MODELS))
def test_real_models(model, make_tube):
    t = make_tube(4, 96)
    found = vascgraph.segment(raw(t, noise=60), model=model)
    assert overlap(found.data, t) > 0.7
