"""Equal node spacing, smooth lines and the vessel walls."""

import itertools
import json
import struct

import numpy as np
import pytest

import vascgraph
from vascgraph import VesselGraph


def closed(mesh):
    """Every edge of the mesh is used as often in one direction as in the other."""
    t = mesh.triangles.astype(np.int64)
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    n = len(mesh.points)
    return np.array_equal(np.sort(e[:, 0] * n + e[:, 1]), np.sort(e[:, 1] * n + e[:, 0]))


@pytest.mark.parametrize("step", [0.5, 1, 2])
def test_equal_steps(graph, step):
    before = graph.positions.copy()
    even = graph.resample(step)
    np.testing.assert_array_equal(graph.positions, before)
    for name in ("n_loops", "n_parts"):
        assert getattr(even, name) == getattr(graph, name)
    assert sorted(map(tuple, even.positions[even.degrees != 2])) == sorted(
        map(tuple, graph.positions[graph.degrees != 2])
    )
    old, new = graph.vessels(), even.vessels()
    assert len(old) == len(new)
    for v in new:
        links = np.linalg.norm(np.diff(even.positions[v["nodes"]], axis=0), axis=1)
        assert links.max() <= 1.5 * step  # a whole number of steps fits in each vessel
        if len(links) > 6:
            assert np.median(links) == pytest.approx(step, rel=0.1) and links.std() < 0.12 * step
    assert even.total_length == pytest.approx(graph.total_length, rel=0.02)
    assert even.info["node_spacing"] == step


def test_steps_in_length_and_in_voxels():
    line = VesselGraph([[0, 0, 0], [10, 0, 0]], [1, 2], [[0, 1]], "um", {"spacing": (0.5, 0.5, 2)})
    assert line.voxel == 0.5
    assert line.resample(1).n_edges == 20 and line.resample(1, voxels=False).n_edges == 10
    even = line.resample(2.5, voxels=False)
    order = np.argsort(even.positions[:, 0])
    np.testing.assert_allclose(even.positions[order, 0], [0, 2.5, 5, 7.5, 10])
    np.testing.assert_allclose(even.radii[order], [1, 1.25, 1.5, 1.75, 2])
    unknown = VesselGraph(line.positions, line.radii, line.edges)
    with pytest.raises(ValueError, match="voxels=False"):
        unknown.resample(1)
    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            line.resample(bad)


def test_large_steps_keep_the_shape():
    # a ring alone, two vessels side by side between the same junctions, a loop on one junction, and a lone node
    ring = [[9, 9, 0], [10, 9, 0], [10, 10, 0], [9, 10, 0]]
    ladder = [[0, 0, 0], [1, 1, 0], [1, -1, 0], [2, 0, 0], [3, 1, 0], [3, -1, 0], [-1, 0, 0]]
    points = np.array([*ring, *ladder, [20, 20, 20]], float)
    links = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 7], [4, 6], [6, 7], [7, 8], [8, 9], [9, 7], [10, 4]]
    g = VesselGraph(points, np.ones(len(points)), links)
    even = g.resample(50, voxels=False)
    assert even.n_loops == g.n_loops == 3 and even.n_parts == g.n_parts == 3
    pairs = np.sort(even.edges, axis=1)
    assert len(np.unique(pairs, axis=0)) == len(pairs) and (pairs[:, 0] != pairs[:, 1]).all()
    assert VesselGraph([], [], []).resample(1, voxels=False).n_nodes == 0


def test_smooth_lines_stay_near(graph):
    smooth = graph.smooth()
    np.testing.assert_array_equal(smooth.edges, graph.edges)
    assert np.linalg.norm(smooth.positions - graph.positions, axis=1).max() < 2
    ends = graph.ends
    np.testing.assert_allclose(smooth.positions[ends], graph.positions[ends], atol=1e-4)
    same = graph.smooth(0)
    np.testing.assert_allclose(same.positions, graph.positions, atol=0)

    noise = np.random.default_rng(0)
    x = np.arange(0, 100, 1.5)
    bumpy = VesselGraph(np.stack([x, noise.normal(0, 0.4, len(x)), 0 * x], 1), 3 + noise.normal(0, 0.4, len(x)),
                        np.stack([np.arange(len(x) - 1), np.arange(1, len(x))], 1))  # fmt: skip
    calm = bumpy.smooth()
    assert calm.radii.std() < 0.5 * bumpy.radii.std()
    assert calm.total_length < bumpy.total_length


def test_straight_tube_has_the_right_wall():
    g = VesselGraph([[0, 0, 0], [40, 0, 0]], [3, 3], [[0, 1]], "um", {"spacing": (1, 1, 1)})
    m = g.surface()
    assert closed(m)
    middle = (m.points[:, 0] > 5) & (m.points[:, 0] < 35)
    # corners a little outside and flat triangles a little inside, so that the volume is right
    from_axis = np.hypot(*m.points[middle, 1:].T)
    assert 3 < from_axis.min() and from_axis.max() < 3.15
    for detail in (0.3, 0.6, 1):
        assert g.surface(detail=detail).volume == pytest.approx(np.pi * 9 * 40 + 4 / 3 * np.pi * 27, rel=0.01)
    out = m.points - np.stack([m.points[:, 0].clip(0, 40), *(0 * m.points[:, 1:]).T], 1)
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    assert np.einsum("ij,ij->i", out, m.normals).min() > 0.98


def test_walls_close_around_a_tree(tree, graph):
    m = graph.surface()
    assert closed(m) and set(m.vessel) == set(range(len(graph.vessels())))
    assert m.volume == pytest.approx(tree[0].sum(), rel=0.1)
    in_voxels = graph.surface(detail=0.3).points[:, ::-1]
    # the wall lies on the border of the vessel map
    border = np.argwhere(tree[0] & ~np.roll(tree[0], 1, 0) | tree[0] & ~np.roll(tree[0], -1, 0))
    far = np.sqrt(((border[::40, None] - in_voxels[None]) ** 2).sum(2).min(1))
    assert np.median(far) < 1
    half = VesselGraph(graph.positions / 2, graph.radii / 2, graph.edges, "mm", {"spacing": (0.5, 0.5, 0.5)})
    np.testing.assert_allclose(half.surface().points * 2, m.points, atol=1e-3)


def test_a_crossing_and_a_ring():
    a = np.arange(-20, 21, 2.0)
    n = len(a)
    line = np.stack([a, 0 * a, 0 * a], 1)
    other = np.delete(line[:, [1, 0, 2]], n // 2, axis=0)
    links = [[i, i + 1] for i in range(n - 1)]
    number = [*range(n, n + n // 2), n // 2, *range(n + n // 2, 2 * n - 1)]
    links += list(itertools.pairwise(number))
    cross = VesselGraph(np.concatenate([line, other]), np.full(2 * n - 1, 2.0), links)
    np.testing.assert_allclose(cross.smooth().positions, cross.positions, atol=1e-3)
    m = cross.surface()
    assert closed(m) and m.volume > 2 * np.pi * 4 * 40 - 100
    t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    ring = VesselGraph(np.stack([15 * np.cos(t), 15 * np.sin(t), 0 * t], 1), np.full(60, 2.0),
                       np.stack([np.arange(60), (np.arange(60) + 1) % 60], 1))  # fmt: skip
    m = ring.surface()
    assert closed(m) and m.volume == pytest.approx(2 * np.pi**2 * 15 * 4, rel=0.08)


def line(a, b, radius, step=1.0):
    n = int(np.ceil(np.linalg.norm(np.subtract(b, a)) / step)) + 1
    return np.linspace(a, b, n), np.full(n, float(radius))


def together(*lines):
    """One graph of separate lines."""
    start = np.cumsum([0, *(len(p) for p, _ in lines)])
    links = [np.stack([np.arange(a, b - 1), np.arange(a + 1, b)], 1) for a, b in itertools.pairwise(start)]
    return VesselGraph(*(np.concatenate(v) for v in zip(*lines)), np.concatenate(links))


def corners(mesh):
    p = mesh.points[mesh.triangles].astype(float)
    side = np.roll(p, -1, 1) - p
    side /= np.linalg.norm(side, axis=2, keepdims=True)
    return np.degrees(np.arccos(np.clip(-np.einsum("tij,tij->ti", side, np.roll(side, 1, 1)), -1, 1)))


@pytest.mark.parametrize("detail", [0.3, 0.6, 1, 2])
def test_ready_for_simulation(graph, detail):
    m = graph.surface(detail=detail)
    about = m.check()
    assert about["ok"] and closed(m)
    assert (about["parts"], about["loops"]) == (graph.n_parts, graph.n_loops)
    least = corners(m).min(1)
    assert np.median(least) > 45 and np.percentile(least, 1) > (25 if detail < 1 else 12)
    assert m.volume == pytest.approx(graph.surface(detail=0.4).volume, rel=0.01)


@pytest.mark.parametrize("seed", range(8))
def test_large_triangles_keep_the_vessel_ends(graph, seed):
    # the same vessels, moved by a few hundredths of a voxel, as another compiler or another scan would give them
    moved = graph.positions + np.random.default_rng(seed).normal(0, 0.05, graph.positions.shape)
    g = VesselGraph(moved, graph.radii, graph.edges)
    fine = g.surface(detail=0.4)
    for detail in (1, 2):
        m = g.surface(detail=detail)
        about = m.check()
        assert about["ok"] and (about["parts"], about["loops"]) == (g.n_parts, g.n_loops)
        assert m.volume == pytest.approx(fine.volume, rel=0.01)
        assert np.percentile(corners(m).min(1), 1) > 8
        for side in (np.min, np.max):
            assert abs(side(m.points, 0) - side(fine.points, 0)).max() < 0.4 * graph.radii.max()


@pytest.mark.parametrize("seed", [2, 4, 6])
def test_random_vessels_are_clean(seed):
    # winding vessels of many widths that touch, cross and end in each other
    noise = np.random.default_rng(seed)
    lines = []
    for _ in range(40):
        way = np.cumsum(noise.normal(0, 0.35, (60, 3)), 0) * 0.35 + noise.normal(0, 1, 3)
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        lines.append(
            (
                noise.uniform(0, 90, 3) + np.cumsum(way, 0),
                noise.uniform(0.6, 5) * np.exp(0.1 * noise.normal(size=60)),
            )
        )
    about = together(*lines).surface().check()
    assert about["ok"], about


@pytest.mark.parametrize("distance", [3.2, 3.9, 4.0, 4.1])
def test_vessels_without_a_branch_point_stay_apart(distance):
    side_by_side = together(line([0, 0, 0], [60, 0, 0], 2), line([0, distance, 0], [60, distance, 0], 2))
    across = together(line([0, 0, 0], [60, 0, 0], 2), line([30, -30, distance], [30, 30, distance], 2))
    for g in (side_by_side, across):
        about = g.surface().check()
        assert about["ok"] and about["parts"] == 2 and about["loops"] == 0


def test_a_hairpin_bend_has_no_bridges():
    t = np.linspace(0, np.pi, 30)[1:-1]
    for half in (1.7, 1.9, 2.05, 2.3):  # the two sides overlap, nearly touch or stay apart
        way = np.concatenate([line([-40, half, 0], [0, half, 0], 2)[0],
                              np.stack([half * np.sin(t), half * np.cos(t), 0 * t], 1),
                              line([0, -half, 0], [-40, -half, 0], 2)[0]])  # fmt: skip
        about = together((way, np.full(len(way), 2.0))).surface().check()
        assert about["ok"] and about["parts"] == 1 and about["loops"] == 0, half


@pytest.mark.parametrize("options", [dict(smooth=0), dict(smooth=3), dict(fillet=0), dict(fillet=2)])
def test_clean_with_other_settings(graph, options):
    about = graph.surface(**options).check()
    assert about["ok"] and about["parts"] == graph.n_parts


def test_check_finds_faults(graph):
    m = graph.surface()
    whole = m.triangles
    m.triangles = whole[1:]
    assert m.check()["open_edges"] == 3 and not m.check()["ok"]
    m.triangles = whole
    m.points[whole[0, 0]] += 40
    assert m.check()["crossings"] > 0 and not m.check()["ok"]


def test_files(graph, tmp_path):
    m = graph.surface(detail=1)
    stl = m.save(tmp_path / "a.stl").read_bytes()
    assert struct.unpack_from("<I", stl, 80)[0] == len(m.triangles) and len(stl) == 84 + 50 * len(m.triangles)
    ply = m.save(tmp_path / "a.ply").read_bytes()
    head = ply[: ply.index(b"end_header\n") + 11]
    assert len(ply) == len(head) + 35 * len(m.points) + 13 * len(m.triangles)
    glb = m.save(tmp_path / "a.glb").read_bytes()
    size = struct.unpack_from("<4sIII4s", glb)
    assert size[0] == b"glTF" and size[2] == len(glb) and size[4] == b"JSON"
    about = json.loads(glb[20 : 20 + size[3]])
    assert about["accessors"][3]["count"] == 3 * len(m.triangles)
    with pytest.raises(ValueError, match=r"\.glb, \.ply or \.stl"):
        m.save(tmp_path / "a.obj")


def test_nothing_to_draw():
    empty = VesselGraph([], [], []).surface()
    assert len(empty.triangles) == 0 and empty.volume == 0
    assert vascgraph.SurfaceMesh is type(empty)
    dots = VesselGraph([[0, 0, 0], [0, 0, 0]], [1, 1], [[0, 1]])
    assert closed(dots.surface())
    for bad in (dict(smooth=-1), dict(fillet=9), dict(detail=0)):
        with pytest.raises(ValueError):
            dots.surface(**bad)
    with pytest.raises(ValueError, match="usable number"):
        VesselGraph([[0, 0, np.nan], [1, 0, 0]], [1, 1], [[0, 1]]).surface()
