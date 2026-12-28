"""Changes made by hand to vessel maps and graphs."""

import json
import warnings

import numpy as np
import pytest

import vascgraph
from vascgraph import VesselGraph, Volume, edit, paint, remove_piece
from vascgraph.editing import as_map, change_map, trace


@pytest.fixture
def letter():
    """A Y: three vessels that meet at node 5, with 5 links each."""
    arm = np.arange(1, 6)[:, None]
    p = np.concatenate(
        [[[0, 0, 0]], arm * [1, 0, 0], [5, 0, 0] + arm * [1, 1, 0], [5, 0, 0] + arm * [1, -1, 0]]
    )
    links = [(i, i + 1) for i in range(5)] + [(5, 6), *((i, i + 1) for i in range(6, 10))]
    links += [(5, 11), *((i, i + 1) for i in range(11, 15))]
    return VesselGraph(p, np.linspace(2, 1, 16), links, "um", {"spacing": (1, 1, 1)})


# ---- the vessel map


def test_a_brush_is_round_in_real_lengths():
    empty = Volume(np.zeros((9, 21, 21), "u1"), (1, 1, 2), "um")
    got = paint(empty, [10, 10, 8], 4)
    z, y, x = np.indices(got.data.shape)
    np.testing.assert_array_equal(got.data, (x - 10) ** 2 + (y - 10) ** 2 + (2 * z - 8) ** 2 <= 16)
    assert not empty.data.any() and got.spacing == (1, 1, 2) and got.unit == "um"


@pytest.mark.parametrize("axis", "xyz")
def test_flat_changes_one_slice(axis):
    got = paint(
        np.zeros((20, 20, 20), "u1"), [(5, 6, 7), (12, 13, 7 if axis == "z" else 9)], 2, flat=axis
    ).data
    k = "zyx".index(axis)
    if axis == "z":
        assert np.flatnonzero(got.any((1, 2))).tolist() == [7]
    assert (
        got.any() and got.sum() < paint(np.zeros((20, 20, 20), "u1"), [(5, 6, 7), (12, 13, 9)], 2).data.sum()
    )
    one = paint(np.zeros((20, 20, 20), "u1"), (5, 6, 7), 2, flat=axis).data
    assert np.flatnonzero(one.any(tuple(j for j in range(3) if j != k))).tolist() == [
        {"x": 5, "y": 6, "z": 7}[axis]
    ]
    assert one.sum() == 13


def test_a_thin_brush_leaves_a_connected_line():
    from scipy import ndimage

    got = paint(np.zeros((30, 30, 30), "u1"), [(1, 2, 3), (28, 20, 11)], 0.1).data
    assert ndimage.label(got, np.ones((3, 3, 3)))[1] == 1 and got[3, 2, 1] and got[11, 20, 28]


def test_a_long_stroke_is_the_same_as_its_definition():
    a, b = np.array([3.0, 5, 4]), np.array([90.0, 60, 33])
    got = paint(np.zeros((40, 70, 100), "u1"), [a, b], 2.5).data
    p = np.stack(np.indices(got.shape)[::-1], -1).astype(float)
    t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    far = np.linalg.norm(p - a - t[..., None] * (b - a), axis=-1)
    np.testing.assert_array_equal(got, far <= 2.5)


def test_erasing_and_the_border():
    full = np.ones((10, 10, 10), "u1")
    got = paint(full, [0, 0, 0], 3, erase=True).data
    assert got[0, 0, 0] == 0 and got[0, 0, 3] == 0 and got[0, 0, 4] == 1 and full.all()
    assert paint(full * 0, [-50, 3, 3], 3).data.sum() == 0  # outside
    assert paint(full * 0, [(-50, 3, 3), (50, 3, 3)], 0.5).data.sum() == 10


def test_only_what_changed_is_reported():
    data = np.zeros((20, 20, 20), "u1")
    data[5, 5, 5] = 1
    box, before = change_map(data, (1, 1, 1), dict(do="paint", points=[[5, 5, 5]], radius=1))
    assert box == (slice(4, 7),) * 3 and before.sum() == 1
    data[box] = before
    assert data.sum() == 1
    assert change_map(data, (1, 1, 1), dict(do="paint", points=[[5, 5, 5]], radius=0.1)) is None


def test_a_piece_is_removed_however_long_it_is():
    data = np.zeros((20, 20, 300), "u1")
    data[5, 5, 2:290] = 1
    data[15, 15, 2:290] = 1
    got = remove_piece(data, [100, 5, 5]).data
    assert not got[5].any() and got[15].sum() == 288
    with pytest.raises(ValueError, match="no vessel"):
        remove_piece(data, [100, 9, 5])


def test_bad_strokes_are_refused():
    data = np.zeros((5, 5, 5), "u1")
    for points, radius, flat in (
        ([1, 2], 1, None),
        ([1, 2, np.nan], 1, None),
        ([1, 2, 3], 0, None),
        ([1, 2, 3], 1, "w"),
    ):
        with pytest.raises(ValueError):
            paint(data, points, radius, flat=flat)
    with pytest.raises(ValueError, match="no change called"):
        edit(data, [dict(do="nonsense")])


def test_a_repaired_gap_joins_the_graph(make_tube):
    data = make_tube(3, 48, (1, 0, 0)).astype("u1")
    data[:, :, 20:28] = 0
    volume = Volume(data, (1, 1, 1), "um")
    assert vascgraph.extract(volume).n_parts == 2
    fixed = paint(volume, [(18, 23.5, 23.5), (29, 23.5, 23.5)], 3)
    assert vascgraph.extract(fixed).n_parts == 1


# ---- the graph


def test_a_new_branch(letter):
    got = letter.add_vessel([3, (3, 4, 0)], radius=0.5)
    assert letter.n_nodes == 16 and got.n_nodes == 20 and len(got.junctions) == 2 and got.n_parts == 1
    np.testing.assert_array_equal(got.positions[:16], letter.positions)
    np.testing.assert_allclose(got.positions[-1], (3, 4, 0))
    np.testing.assert_allclose(got.radii[16:], 0.5)
    assert got.total_length == pytest.approx(letter.total_length + 4)


def test_joining_two_ends_closes_a_loop(letter):
    got = letter.add_vessel([10, 15])
    assert got.n_loops == 1 and len(got.ends) == 1
    new = got.radii[16:]
    assert (new < letter.radii[10]).all() and (new > letter.radii[15]).all()
    # nodes that are linked already get a second, separate way
    twice = letter.add_vessel([0, 1])
    assert twice.n_loops == 1 and len(np.unique(np.sort(twice.edges, 1), axis=0)) == twice.n_edges


def test_a_side_branch_is_not_as_wide_as_the_trunk():
    trunk = VesselGraph([[i, 0, 0] for i in range(5)] + [[0, 9, 0], [1, 9, 0], [2, 9, 0]], [10] * 5 + [1] * 3,
                        [(0, 1), (1, 2), (2, 3), (3, 4), (5, 6), (6, 7)])  # fmt: skip
    assert trunk.add_vessel([2, 7]).radii[8:].max() == 1
    assert trunk.add_vessel([4, (4, 5, 0)]).radii[-1] == 10


def test_bad_vessels_are_refused(letter):
    for points in ([3], [3, 3], [3, 99], [3, 4, 5], [3, (1, 2)], [(1, 1, 1), (1, 1, 1)]):
        with pytest.raises(ValueError):
            letter.add_vessel(points)
    with pytest.raises(ValueError):
        letter.add_vessel([3, (3, 4, 0)], radius=-1)


@pytest.mark.parametrize("place", [8, 10, (5, 6), (8.1, 3, 0), [8], [(5, 6)], [[7, 2, 0.4]]])
def test_removing_a_vessel(letter, place):
    got = letter.remove_vessels(place)
    assert got.n_nodes == 11 and got.n_edges == 10 and not len(got.junctions) and len(got.ends) == 2
    np.testing.assert_array_equal(got.positions[:6], letter.positions[:6])
    assert not (got.positions[:, 1] > 0).any() and letter.n_nodes == 16


def test_removing_needs_a_clear_name(letter):
    with pytest.raises(ValueError, match="belongs to 3 vessels"):
        letter.remove_vessels(5)
    with pytest.raises(ValueError, match="not linked"):
        letter.remove_vessels((0, 9))
    assert letter.remove_vessels([2, 8, 13]).n_nodes == 0


def test_changes_can_be_made_again(letter, tmp_path):
    got = letter.add_vessel([3, (3, 4, 0)]).remove_vessels(8).add_vessel([(3, 4, 0), (9, 4, 1)])
    again = edit(letter, got.info["edits"])
    np.testing.assert_allclose(again.positions, got.positions)
    np.testing.assert_array_equal(again.edges, got.edges)
    f = tmp_path / "edits.json"
    f.write_text(json.dumps(dict(graph=got.info["edits"], map=[])))
    assert edit(letter, f).n_nodes == got.n_nodes
    got.save(tmp_path / "g.npz")
    assert vascgraph.load(tmp_path / "g.npz").info["edits"] == got.info["edits"]


def test_a_directed_graph_stays_directed(letter):
    flow = letter.directed([0], [10, 15], notes=[dict(node=10, reason="wide")])
    longer = flow.add_vessel([10, (14, 5, 0)])
    assert isinstance(longer, vascgraph.DirectedGraph)
    assert longer.sinks == [15, longer.n_nodes - 1] and longer.carries.all()
    assert longer.info["openings"][0]["node"] == longer.n_nodes - 1
    with pytest.warns(UserWarning, match="1 source or sink"):
        less = flow.remove_vessels(8)
    assert less.sources == [0] and len(less.sinks) == 1 and less.carries.all() and less.levels.max() == 1
    np.testing.assert_allclose(less.positions[less.sinks[0]], letter.positions[15])
    with pytest.warns(UserWarning, match="sources or sinks"):
        both = flow.add_vessel([10, 15])
    assert both.sinks == [] and both.sources == [0]
    side = flow.add_vessel([2, (2, 5, 0)])
    assert side.sources == [0] and side.sinks == [10, 15] and not side.carries.all()


def test_the_new_vessel_follows_the_image():
    z, y, x = np.indices((24, 60, 100)).astype(float)
    way = 30 + 18 * np.sin(x / 100 * np.pi)
    image = np.exp(-((y - way) ** 2 + (z - 12) ** 2) / 8) + np.random.default_rng(0).normal(0, 0.05, x.shape)
    ends = VesselGraph(
        [(4, 32, 12), (5, 32, 12), (95, 33, 12), (96, 32, 12)],
        [2] * 4,
        [(0, 1), (2, 3)],
        "um",
        {"spacing": (1, 1, 1)},
    )
    truth = lambda p: np.hypot(p[:, 1] - 30 - 18 * np.sin(p[:, 0] / 100 * np.pi), p[:, 2] - 12)
    for volume, dark in ((image, False), (1 - image, True), (image > 0.5, False)):
        got = ends.add_vessel(
            [1, 2], follow=Volume(volume.astype("f4" if volume.dtype != bool else "?")), dark=dark
        )
        off = truth(got.positions[4:])
        assert got.n_parts == 1 and np.median(off) < 1 and off.max() < 2.5
    assert 1.5 < np.median(got.radii[4:]) < 3.2  # measured in the map; the tube has a radius of 2.35
    assert truth(ends.add_vessel([1, 2]).positions[4:]).max() > 10


def test_a_large_box_is_searched_with_joined_voxels():
    data = np.zeros((80, 200, 300), "u1")
    data[38:43, 98:103] = 1
    line, radii = trace(Volume(data, (0.5, 0.5, 1)), [(5, 50, 40), (145, 50, 40)])
    assert abs(line[2:-2, 1] - 50).max() < 1.5 and len(radii) == len(line)


def test_changes_on_a_real_map():
    volume = vascgraph.sample("two-photon-map")
    graph = vascgraph.extract(volume)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        longest = max(graph.vessels(), key=lambda v: v["length"])["nodes"]
        cut = graph.remove_vessels(int(longest[len(longest) // 2]))
        assert cut.total_length < graph.total_length
        a, b = (int(((cut.positions - graph.positions[n]) ** 2).sum(1).argmin()) for n in longest[[0, -1]])
        back = cut.add_vessel([a, b], follow=volume)
    assert back.total_length == pytest.approx(graph.total_length, rel=0.03)
    assert as_map(volume).data.max() == 1


# ---- the command line


@pytest.fixture
def run(capsys):
    from vascgraph.__main__ import main

    def run(*argv):
        code = main(["edit", *map(str, argv)])
        said = capsys.readouterr()
        return code, said.out + said.err

    return run


def test_editing_a_map_on_the_command_line(run, tmp_path):
    data = np.zeros((20, 20, 40), "u1")
    data[10, 10, :15] = data[10, 10, 25:] = data[3, 3, 3] = 1
    vascgraph.save_volume(Volume(data, (0.5, 0.5, 1), "um"), tmp_path / "in.nii.gz")
    code, said = run(tmp_path / "in.nii.gz", tmp_path / "out.nii.gz", "--radius", 0.1, "--paint", "7,5,10", "12.5,5,10",
                     "--remove-piece", "1.5,1.5,3", "--erase", "0,5,10")  # fmt: skip
    assert code == 0 and "wrote" in said
    out = vascgraph.read_volume(tmp_path / "out.nii.gz")
    assert (
        out.spacing == (0.5, 0.5, 1) and out.data[10, 10].tolist() == [0] + [1] * 39 and out.data.sum() == 39
    )
    (tmp_path / "e.json").write_text(json.dumps(dict(map=[dict(do="paint", points=[[0, 0, 0]], radius=0.1)])))
    assert run(tmp_path / "out.nii.gz", tmp_path / "again.nii", "--edits", tmp_path / "e.json")[0] == 0
    assert vascgraph.read_volume(tmp_path / "again.nii").data.sum() == 40


def test_editing_a_graph_on_the_command_line(run, letter, tmp_path):
    letter.directed([0], [10, 15]).save(tmp_path / "g.npz")
    code, said = run(tmp_path / "g.npz", "--list")
    assert code == 0 and len(said.splitlines()) == 4 and "from node" in said
    # numbers are those of the file, also after a vessel was removed
    code, said = run(
        tmp_path / "g.npz", tmp_path / "out.npz", "--remove", 8, "--add", 15, "12,0,0", "--add", 13, 2
    )
    got = vascgraph.load(tmp_path / "out.npz")
    assert code == 0 and "note:" in said and got.n_loops == 1 and len(got.sinks) == 1
    assert got.positions[got.sinks[0]].tolist() == [12, 0, 0]
    assert run(tmp_path / "g.npz", tmp_path / "x.npz", "--remove", 5)[0] == 1


def test_wrong_options_are_refused(run, tmp_path):
    for argv in (["a.npz"], ["a.npz", "b.npz"], ["a.npz", "b.npz", "--paint", "1,2,3"], ["a.nii", "b.nii", "--paint", "1,2,3"],
                 ["a.nii", "b.nii", "--remove", "3"], ["a.npz", "b.npz", "--add", "1,2"], ["a.npz", "b.txt", "--remove", "1"]):  # fmt: skip
        with pytest.raises(SystemExit):
            run(*argv)
