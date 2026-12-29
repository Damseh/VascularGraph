"""The graph must match vessels whose shape is known."""

import os
import subprocess
import sys
import threading

import numpy as np
import pytest

import vascgraph
from vascgraph import Settings, extract


def dense(g, step=0.25):
    a, b = g.positions[g.edges[:, 0]], g.positions[g.edges[:, 1]]
    t = np.arange(0, 1, step)[None, :, None]
    return (a[:, None] * (1 - t) + b[:, None] * t).reshape(-1, 3)


def distance(a, b):
    return np.array([np.linalg.norm(b - p, axis=1).min() for p in a])


def test_shape_of_known_tree(tree, graph):
    _, true = tree
    assert (graph.n_parts, graph.n_loops) == (1, 1)
    assert len(graph.junctions) == len(true.junctions) == 4
    assert len(graph.ends) == len(true.ends) == 5
    assert graph.total_length == pytest.approx(true.total_length, rel=0.05)


def test_positions_of_known_tree(tree, graph):
    _, true = tree
    assert distance(dense(graph), dense(true)).mean() < 0.5
    assert (distance(dense(true), dense(graph)) < 2).mean() > 0.97
    assert distance(true.positions[true.junctions], graph.positions[graph.junctions]).max() < 3


@pytest.mark.parametrize("radius, limit", [(1.5, 0.12), (2, 0.1), (3, 0.1), (5, 0.1), (8, 0.15)])
def test_radius_of_a_tube(make_tube, radius, limit):
    g = extract(make_tube(radius))
    middle = np.linalg.norm(g.positions - 23.5, axis=1) < 12
    assert middle.sum() >= 5
    assert abs(g.radii[middle].mean() - radius) < limit


@pytest.mark.parametrize("radius", [1.2, 1.5, 1.8])
@pytest.mark.parametrize("angle", [0.2, 0.35, 0.5])
def test_thin_vessels_reach_their_ends(radius, angle):
    p = np.stack(np.mgrid[:24, :40, :70], -1).astype(float)  # z, y, x
    a, d = np.array([12.0, 12.0, 8.0]), np.array([0.18, np.sin(angle), np.cos(angle)])
    d /= np.linalg.norm(d)
    t = np.clip((p - a) @ d, 0, 45)[..., None]
    g = extract(np.linalg.norm(p - a - t * d, axis=-1) <= radius)
    ends = np.array([a, a + 45 * d])[:, ::-1]
    assert distance(ends, g.positions).max() < 1


def test_ring_keeps_its_loop():
    z, y, x = np.mgrid[:20, :60, :60] - np.array([9.5, 29.5, 29.5])[:, None, None, None]
    g = extract(np.hypot(np.hypot(x, y) - 20, z) < 3)
    assert (g.n_loops, g.n_parts, len(g.ends)) == (1, 1, 0)
    assert g.total_length == pytest.approx(2 * np.pi * 20, rel=0.05)


def test_separate_vessels_stay_separate():
    v = np.zeros((30, 60, 30), bool)
    v[8:12, 5:55, 8:12] = v[20:24, 5:55, 20:24] = True
    assert extract(v).n_parts == 2


@pytest.mark.parametrize("block, margin", [(32, 16), (48, 8), (200, 16)])
def test_blocks_give_the_same_vessels(tree, graph, block, margin):
    g = extract(tree[0], block=block, margin=margin)
    assert (g.n_loops, g.n_parts, len(g.junctions)) == (1, 1, 4)
    assert distance(dense(g), dense(graph)).mean() < 0.35
    assert g.info["blocks"] == max(1, round(96 / block)) ** 3


def test_same_result_every_time(tree, graph):
    for threads in (1, 3):
        g = extract(tree[0], threads=threads)
        np.testing.assert_array_equal(g.positions, graph.positions)
        np.testing.assert_array_equal(g.edges, graph.edges)
        np.testing.assert_array_equal(g.radii, graph.radii)


def test_axes_are_x_y_z(make_tube):
    for axis in range(3):
        d = np.eye(3)[axis]
        g = extract(make_tube(3, direction=d))
        spread = np.ptp(g.positions, axis=0)
        assert spread[axis] > 25 and np.delete(spread, axis).max() < 3


def test_spacing_scales_the_graph(tree, graph):
    g = extract(tree[0], spacing=(0.5, 0.5, 0.5), unit="mm")
    np.testing.assert_allclose(g.positions, graph.positions * 0.5)
    np.testing.assert_allclose(g.radii, graph.radii * 0.5)
    assert g.unit == "mm"


@pytest.mark.parametrize("spacing", [(1, 1, 2), (2, 1, 1), (1.3, 1, 2.4)])
def test_unequal_spacing(spacing):
    v, true = vascgraph.synthetic_vessels(spacing=spacing)
    g = extract(v, spacing=spacing)
    assert (g.n_loops, g.n_parts, len(g.ends)) == (1, 1, 5)
    j = g.positions[g.junctions]  # two nodes may share the place where four vessels meet
    assert distance(j, true.positions[true.junctions]).max() < 3
    assert distance(true.positions[true.junctions], j).max() < 3
    assert distance(dense(g), dense(true)).mean() < 0.6
    wide = extract(v, spacing=spacing, block=40)
    assert (wide.n_loops, wide.n_parts) == (1, 1)


def test_coarser_grid(tree):
    g = extract(tree[0], grid=1.5)
    assert g.info["grid_shape"] == (64, 64, 64)
    assert (g.n_loops, g.n_parts) == (1, 1)
    assert distance(dense(g), dense(tree[1])).mean() < 0.7


@pytest.mark.parametrize(
    "dtype", ["bool", "u1", "i1", "u2", ">u2", "i4", "u8", "i8", "f2", "f4", ">f4", "f8"]
)
def test_voxel_types(tree, graph, dtype):
    np.testing.assert_array_equal(extract(tree[0].astype(dtype)).positions, graph.positions)


def test_memory_layouts(tree, graph):
    v = tree[0]
    for a in (np.asfortranarray(v), np.repeat(v, 2, 1)[:, ::2], v[::-1][::-1]):
        np.testing.assert_array_equal(extract(a).positions, graph.positions)


def test_input_is_not_changed(tree):
    v = tree[0].astype("u1")
    v.flags.writeable = False
    before = v.copy()
    extract(v)
    np.testing.assert_array_equal(v, before)


def test_threshold(tree, graph):
    p = np.where(tree[0], 0.8, 0.3)
    np.testing.assert_array_equal(extract(p, threshold=0.5).positions, graph.positions)
    np.testing.assert_array_equal(extract(tree[0].astype("i8") * 9, threshold=5).positions, graph.positions)


def test_nan_is_background(tree, graph):
    p = np.where(tree[0], 1.0, np.nan)
    np.testing.assert_array_equal(extract(p).positions, graph.positions)


@pytest.mark.parametrize("shape", [(20, 20, 20), (1, 1, 1), (1, 40, 40)])
def test_empty_volume(shape):
    g = extract(np.zeros(shape, "u1"))
    assert g.n_nodes == g.n_edges == g.n_parts == 0
    assert g.vessels() == [] and g.summary()["total_length"] == 0


def test_odd_volumes_do_not_crash():
    one = np.zeros((9, 9, 9), "u1")
    one[4, 4, 4] = 1
    extract(one)
    extract(np.ones((1, 1, 1), "u1"))
    extract(np.ones((24, 24, 24), "u1"))
    flat = np.zeros((1, 50, 50), "u1")
    flat[0, 20:26, 5:45] = 1
    g = extract(flat)
    assert g.n_parts == 1 and np.ptp(g.positions[:, 0]) > 20


def test_random_noise_does_not_crash():
    r = np.random.default_rng(0)
    for p in (0.02, 0.3, 0.7):
        g = extract(r.random((40, 50, 45)) < p, block=20, margin=4)
        assert np.isfinite(g.positions).all() and (g.radii > 0).all()


def test_basic_mode(tree):
    g = extract(tree[0], accuracy=False)
    assert (g.n_loops, g.n_parts) == (1, 1)
    assert g.info["junctions_placed"] == 0


def test_settings(tree):
    g = extract(tree[0], settings=Settings(polygon_area=1e6, polygon_size=200))
    assert g.n_loops == 0  # every loop may now be closed


def test_progress_reports_all_blocks(tree):
    seen = []
    extract(tree[0], block=48, progress=lambda *a: seen.append(a))
    assert [a for a in seen if a[0] == "blocks"] == [("blocks", i + 1, 8) for i in range(8)]
    assert {a[0] for a in seen} >= {"blocks", "contract", "refine", "centre", "details"}


def test_error_in_progress_stops_the_run(tree):
    def stop(stage, done, total):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        extract(tree[0], block=32, progress=stop)
    assert extract(tree[0]).n_nodes  # and the next run works


def test_two_runs_at_once(tree, graph):
    out = []
    jobs = [threading.Thread(target=lambda: out.append(extract(tree[0], threads=2))) for _ in range(3)]
    [j.start() for j in jobs]
    [j.join() for j in jobs]
    assert len(out) == 3
    for g in out:
        np.testing.assert_array_equal(g.positions, graph.positions)


@pytest.mark.parametrize(
    "change, message",
    [
        (dict(spacing=(1, 1)), "three numbers"),
        (dict(spacing=(1, 0, 1)), "positive"),
        (dict(spacing=(1, float("nan"), 1)), "positive"),
        (dict(grid=-1), "grid"),
        (dict(block=5), "block"),
        (dict(margin=0), "margin"),
        (dict(threads=0), "threads"),
        (dict(threshold=float("inf")), "threshold"),
        (dict(settings=Settings(speed=0)), "speed"),
    ],
)
def test_wrong_options(tree, change, message):
    with pytest.raises(ValueError, match=message):
        extract(tree[0], **change)


def test_wrong_arrays():
    with pytest.raises(ValueError, match="3D"):
        extract(np.zeros((5, 5)))
    with pytest.raises(ValueError, match="empty"):
        extract(np.zeros((5, 0, 5)))
    with pytest.raises(TypeError, match="complex"):
        extract(np.zeros((5, 5, 5), complex))


@pytest.mark.parametrize("before", [{}, {"OMP_WAIT_POLICY": "active"}])
def test_environment_is_left_alone(before):
    """Loading the C++ code sets how its threads wait, without a trace in the calling program."""
    names = ("OMP_WAIT_POLICY", "GOMP_SPINCOUNT", "KMP_BLOCKTIME")
    env = {k: v for k, v in os.environ.items() if k not in names} | before
    code = f"import os, vascgraph; print({{k: v for k, v in os.environ.items() if k in {names!r}}})"
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert r.stdout.strip() == repr(before)


@pytest.mark.parametrize("apart, count", [(0, 1), (1, 2), (2, 2)])
@pytest.mark.parametrize("radius", [3, 5])
def test_crossings_count_once(radius, apart, count):
    """Two branches at one place are one junction, and branches a vessel radius apart stay two."""
    side = 6 * radius + 14
    z, y, x = np.indices((2 * side + 1,) * 3)
    for shift in ((0, 0, 0), (0.3, -0.4, 0.2), (-0.3, 0.1, 0.4)):
        far = np.stack([x, y, z], -1) - (side + np.array(shift))
        gap = apart * radius / 2
        v = far[..., 1] ** 2 + far[..., 2] ** 2 <= radius**2
        for way in (-1, 1):  # one branch up and one down
            v |= ((far[..., 0] - way * gap) ** 2 + far[..., 2] ** 2 <= (0.8 * radius) ** 2) & (
                way * far[..., 1] >= 0
            )
        g = extract(v)
        assert (len(g.junctions), len(g.ends), g.n_loops, g.n_parts) == (count, 4, 0, 1)


def test_many_crossings(tree):
    """The tree has three places where three vessels meet and one where four do."""
    g = extract(np.tile(tree[0], (1, 3, 3)))
    assert (len(g.junctions), len(g.ends), g.n_loops, g.n_parts) == (36, 45, 9, 9)
