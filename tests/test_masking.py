import warnings

import nibabel
import numpy as np
import pytest

import vascgraph


@pytest.fixture
def scan():
    data = np.random.default_rng(0).integers(100, 900, (12, 20, 30)).astype("i2")
    return vascgraph.Volume(data, (1, 1, 2), "mm", "scan")


def test_apply_mask(scan):
    mask = np.zeros(scan.data.shape, "f4")
    mask[3:9, 5:15, 5:25] = 0.5
    mask[0, 0, 0] = np.nan
    out = vascgraph.apply_mask(scan, mask)
    np.testing.assert_array_equal(out.data[mask > 0], scan.data[mask > 0])
    assert (out.data[~(mask > 0)] == scan.data.min()).all()
    assert out.data.dtype == scan.data.dtype and out.spacing == scan.spacing and out.unit == "mm"


def test_grow_is_a_distance(scan):
    mask = np.zeros(scan.data.shape, bool)
    mask[6, 10, 15] = True
    inside = vascgraph.read_mask(mask, scan, grow=2)  # slices are 2 apart, so one slice up and down
    z, y, x = np.nonzero(inside)
    assert (z.min(), z.max(), y.min(), y.max(), x.min(), x.max()) == (5, 7, 8, 12, 13, 17)
    assert inside.sum() == 13 + 2 and mask.sum() == 1
    assert vascgraph.read_mask(mask, scan, grow=2, spacing=(1, 1, 5)).sum() == 13


def test_wrong_masks(scan):
    with pytest.raises(ValueError, match="30 x 20 x 11 voxels and the volume has 30 x 20 x 12"):
        vascgraph.read_mask(np.ones((11, 20, 30)), scan)
    with pytest.raises(ValueError, match="empty"):
        vascgraph.read_mask(np.zeros(scan.data.shape), scan)
    with pytest.raises(ValueError, match="grow by 0"):
        vascgraph.read_mask(np.ones(scan.data.shape), scan, grow=-1)
    with pytest.warns(UserWarning, match="removes nothing"):
        vascgraph.read_mask(np.ones(scan.data.shape), scan)


def test_extract_inside_a_mask(tree):
    half = np.zeros(tree[0].shape, bool)
    half[:, :, 48:] = True
    a = vascgraph.extract(tree[0], mask=half)
    b = vascgraph.extract(tree[0] * half)
    np.testing.assert_array_equal(a.positions, b.positions)


def _meta(path, data, matrix, offset):
    path.write_bytes(
        f"ObjectType = Image\nNDims = 3\nTransformMatrix = {matrix}\nOffset = {offset}\nElementSpacing = 1 1 2\n"
        "DimSize = 30 20 12\nElementType = MET_UCHAR\nElementDataFile = LOCAL\n".encode()
        + data.tobytes()
    )


def test_a_mirrored_mask_gives_a_warning(tmp_path):
    data = np.zeros((12, 20, 30), "u1")
    data[4:8, 5:15, 5:12] = 1
    place = np.array([[-1.0, 0, 0, 40], [0, -1, 0, 60], [0, 0, 2, -30], [0, 0, 0, 1]])
    mirrored = place.copy()
    mirrored[0] = 1, 0, 0, 11
    for name, where in (
        ("scan", place),
        ("mask", place),
        ("mirrored", mirrored),
        ("plain", np.diag([1, 1, 2, 1])),
    ):
        nibabel.save(nibabel.Nifti1Image(data.T, where), tmp_path / f"{name}.nii.gz")
    _meta(tmp_path / "mask.mha", data, "1 0 0 0 1 0 0 0 1", "-40 -60 -30")  # the same place
    _meta(tmp_path / "mirrored.mha", data, "-1 0 0 0 1 0 0 0 1", "-11 -60 -30")
    scan = vascgraph.read_volume(tmp_path / "scan.nii.gz")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for name in ("mask.nii.gz", "plain.nii.gz", "mask.mha"):
            vascgraph.read_mask(tmp_path / name, scan)
    for name in ("mirrored.nii.gz", "mirrored.mha"):
        with pytest.warns(UserWarning, match="shifted or mirrored"):
            vascgraph.read_mask(tmp_path / name, scan)
