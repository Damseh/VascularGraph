import subprocess
import sys

import numpy as np
import pytest

import vascgraph
from vascgraph.__main__ import main


@pytest.fixture
def raw(tree, tmp_path):
    f = tmp_path / "v.raw"
    f.write_bytes(tree[0].astype("u1").tobytes())
    return str(f)


def test_run(raw, graph, tmp_path, capsys):
    out = tmp_path / "g.npz"
    assert main([raw, str(out), "--size", "96,96,96"]) == 0
    np.testing.assert_array_equal(vascgraph.load(out).positions, graph.positions)
    said = capsys.readouterr().err
    assert "no voxel spacing" in said and "4 junctions" in said


def test_options(raw, tmp_path, capsys):
    out = tmp_path / "g.csv"
    args = [
        raw,
        str(out),
        "--size",
        "96,96,96",
        "--spacing",
        "1,1,2",
        "--unit",
        "mm",
        "--block",
        "64",
        "--threads",
        "2",
        "--quiet",
    ]
    assert main(args) == 0
    assert (tmp_path / "g_nodes.csv").read_text().startswith("id,x_mm")
    assert capsys.readouterr().err == ""


def test_equal_nodes_and_surface(raw, tmp_path):
    out, walls = tmp_path / "g.npz", tmp_path / "walls.stl"
    args = [raw, str(out), "--size", "96,96,96", "--node-spacing", "2", "--surface", str(walls), "--quiet"]
    assert main(args) == 0
    assert vascgraph.load(out).info["node_spacing"] == 2 and walls.stat().st_size > 1000
    for bad in (["--node-spacing", "0"], ["--surface", "walls.doc"]):
        with pytest.raises(SystemExit):
            main([raw, str(out), *bad])


def test_largest_part(tmp_path, two_trees, capsys):
    volume, both = two_trees
    f, out = str(vascgraph.save_volume(volume, tmp_path / "v.nii")), tmp_path / "g.npz"
    assert main([f, str(out), "--largest-part", "--node-spacing", "2"]) == 0
    g = vascgraph.load(out)
    assert g.n_parts == 1 and g.info["node_spacing"] == 2 and g.info["largest_part"]["parts"] == both.n_parts
    assert f"kept the largest of {both.n_parts} connected parts" in capsys.readouterr().err


def test_mask(raw, tree, tmp_path, capsys):
    mask, out = tmp_path / "half.raw", tmp_path / "g.npz"
    half = np.zeros(tree[0].shape, "u1")
    half[:, :, 48:] = 1
    mask.write_bytes(half.tobytes())  # as large as the volume, so its size need not be given
    args = [raw, str(out), "--size", "96,96,96"]
    assert main([*args, "--mask", str(mask)]) == 0
    assert vascgraph.load(out).positions[:, 0].min() > 46
    before = mask.read_bytes()
    assert main([*args, "--mask", str(tmp_path / "none.nii")]) == 1 and mask.read_bytes() == before
    for bad in (["--mask-grow", "2"], ["--mask", str(mask), "--mask-grow", "-1"]):
        with pytest.raises(SystemExit):
            main([*args, *bad])


def test_notes_of_saving_are_single_lines(raw, tmp_path, capsys):
    assert main([raw, str(tmp_path / "g.swc"), "--size", "96,96,96"]) == 0
    assert "note: an .swc file cannot hold loops: 1 links" in capsys.readouterr().err


def test_errors(raw, tmp_path, capsys):
    assert main([raw, str(tmp_path / "g.csv")]) == 1
    assert main([str(tmp_path / "none.nii"), str(tmp_path / "g.csv")]) == 1
    assert "no such file" in capsys.readouterr().err
    for bad in (["--spacing", "1,2"], ["--size", "a,b,c"], ["--nonsense"]):
        with pytest.raises(SystemExit):
            main([raw, str(tmp_path / "g.csv"), *bad])
    with pytest.raises(SystemExit):
        main([raw, "g.xyz"])


def test_as_a_program():
    r = subprocess.run(
        [sys.executable, "-m", "vascgraph", "--version"], capture_output=True, text=True, check=False
    )
    assert r.returncode == 0 and vascgraph.__version__ in r.stdout
