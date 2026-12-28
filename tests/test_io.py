"""Every file type must give the same voxels, spacing and graph."""

import gzip
import struct
import zlib

import numpy as np
import pytest
import tifffile

import vascgraph
from vascgraph import extract, read_volume

SPACING = (0.65, 0.65, 1.95)


@pytest.fixture(scope="module")
def data():
    v, _ = vascgraph.synthetic_vessels(
        64, spacing=(1, 1.25, 3)
    )  # the three sides differ, so mixed-up axes show
    assert len(set(v.shape)) == 3
    return v.astype("u1")


@pytest.fixture(scope="module")
def expected(data):
    return extract(data, spacing=SPACING, unit="um")


def nifti(v, e="<", code=2, dim=3, unit=3, extra=1):
    h = bytearray(352)
    z, y, x = v.shape
    struct.pack_into(e + "i", h, 0, 348)
    struct.pack_into(e + "8h", h, 40, dim, x, y, z, extra, 1, 1, 1)
    struct.pack_into(e + "h", h, 70, code)
    struct.pack_into(e + "8f", h, 76, 1, *SPACING, 0, 0, 0, 0)
    struct.pack_into(e + "f", h, 108, 352)
    h[123] = unit
    h[344:348] = b"n+1\0"
    return bytes(h) + v.tobytes()


def write(kind, v, d):
    z, y, x = v.shape
    size, space = f"{x} {y} {z}", " ".join(map(str, SPACING))
    meta = f"ObjectType = Image\nNDims = 3\nDimSize = {size}\nElementSpacing = {space}\n"
    nrrd = f"NRRD0004\n# a comment\ntype: %s\ndimension: 3\nsizes: {size}\nendian: %s\nencoding: %s\n"
    if kind == "nii":
        (d / "a.nii").write_bytes(nifti(v))
    elif kind == "nii big-endian":
        (d / "a.nii").write_bytes(nifti(v.astype(">i2") * 300, ">", 4))
    elif kind == "nii float":
        (d / "a.nii").write_bytes(nifti(v.astype("<f4"), code=16))
    elif kind == "nii.gz":
        (d / "a.nii.gz").write_bytes(gzip.compress(nifti(v)))
    elif kind == "nrrd":
        (d / "a.nrrd").write_bytes(
            (
                nrrd % ("uchar", "little", "raw") + f'spacings: {space}\nspace units: "um" "um" "um"\n\n'
            ).encode()
            + v.tobytes()
        )
    elif kind == "nrrd gzip directions":
        a, b, c = SPACING
        head = (
            nrrd % ("uint16", "big", "gzip")
            + f"space: left-posterior-superior\nspace directions: ({a},0,0) (0,-{b},0) (0,0,{c})\n\n"
        )
        (d / "a.nrrd").write_bytes(head.encode() + gzip.compress(v.astype(">u2").tobytes()))
    elif kind == "nhdr":
        (d / "a.nhdr").write_text(
            nrrd % ("uchar", "little", "raw") + f"spacings: {space}\ndata file: b.raw\n\n"
        )
        (d / "b.raw").write_bytes(v.tobytes())
    elif kind == "mha":
        (d / "a.mha").write_bytes(
            (meta + "ElementType = MET_UCHAR\nElementDataFile = LOCAL\n").encode() + v.tobytes()
        )
    elif kind == "mha compressed":
        (d / "a.mha").write_bytes(
            (meta + "CompressedData = True\nElementType = MET_UCHAR\nElementDataFile = LOCAL\n").encode()
            + zlib.compress(v.tobytes())
        )
    elif kind == "mhd big-endian":
        (d / "a.mhd").write_text(
            meta + "BinaryDataByteOrderMSB = True\nElementType = MET_SHORT\nElementDataFile = b.raw\n"
        )
        (d / "b.raw").write_bytes(v.astype(">i2").tobytes())
    elif kind == "mhd header size":
        (d / "a.mhd").write_text(meta + "HeaderSize = -1\nElementType = MET_UCHAR\nElementDataFile = b.raw\n")
        (d / "b.raw").write_bytes(b"skip me" + v.tobytes())
    elif kind.startswith("tif"):
        zipped = "zlib" if "zlib" in kind else None
        info = dict(
            resolution=(1 / SPACING[0], 1 / SPACING[1]),
            imagej=True,
            metadata=dict(axes="ZYX", spacing=SPACING[2], unit="um"),
        )
        tifffile.imwrite(d / "a.tif", v * 255, compression=zipped, **info)
    return next(p for p in sorted(d.iterdir()) if p.name.startswith("a."))


KINDS = [
    "nii", "nii big-endian", "nii float", "nii.gz", "nrrd", "nrrd gzip directions", "nhdr",
    "mha", "mha compressed", "mhd big-endian", "mhd header size", "tif", "tif zlib",
]  # fmt: skip


@pytest.mark.parametrize("kind", KINDS)
def test_formats(kind, data, expected, tmp_path):
    f = write(kind, data, tmp_path)
    v = read_volume(f)
    np.testing.assert_array_equal(np.asarray(v.data) > 0, data > 0)
    assert v.spacing == pytest.approx(SPACING, rel=1e-5)
    assert v.unit == ("mm" if kind.startswith(("mh", "nrrd gzip")) else "unit" if kind == "nhdr" else "um")
    g = extract(f)
    np.testing.assert_allclose(g.positions, expected.positions, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(g.edges, expected.edges)
    assert g.unit == v.unit


def test_raw(data, expected, tmp_path):
    f = tmp_path / "a.raw"
    f.write_bytes(data.tobytes())
    v = read_volume(f, shape=data.shape[::-1])
    np.testing.assert_array_equal(extract(v, spacing=SPACING).positions, expected.positions)
    with pytest.raises(ValueError, match="size"):
        read_volume(f)
    with pytest.raises(ValueError, match="bytes"):
        read_volume(f, shape=(3, 3, 3))


def test_user_spacing_wins(data, tmp_path):
    f = write("nii", data, tmp_path)
    a, b = extract(f, spacing=(1, 1, 1)), extract(data)
    np.testing.assert_array_equal(a.positions, b.positions)
    assert a.unit == "um" and a.info["spacing"] == (1, 1, 1)


def test_tiff_without_slice_distance(data, tmp_path):
    f = tmp_path / "a.tif"
    tifffile.imwrite(f, data, resolution=(2, 2), photometric="minisblack")
    assert read_volume(f).spacing is None
    with pytest.warns(UserWarning, match="no voxel spacing"):
        assert extract(f).unit == "voxel"


def test_temporary_files_go_away(data, tmp_path, monkeypatch):
    import tempfile

    (tmp_path / "t").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "t"))
    f = write("nii.gz", data, tmp_path)
    v = read_volume(f)
    assert len(list((tmp_path / "t").iterdir())) == 1
    del v
    import gc

    gc.collect()
    assert not list((tmp_path / "t").iterdir())


def damaged(d, data):
    z = nifti(data)
    (d / "short.nii").write_bytes(z[:5000])
    (d / "tiny.nii").write_bytes(b"abc")
    (d / "noise.nii").write_bytes(bytes(range(256)) * 4)
    (d / "cut.nii.gz").write_bytes(gzip.compress(z)[:-100])
    (d / "notgz.nii.gz").write_bytes(z)
    (d / "four.nii").write_bytes(nifti(data, dim=4, extra=2))
    (d / "type.nii").write_bytes(nifti(data, code=128))
    (d / "a.nrrd").write_bytes(b"hello")
    (d / "b.nrrd").write_bytes(b"NRRD0004\ntype: uchar\ndimension: 3\n\n")
    (d / "a.mha").write_bytes(b"NDims = 3\nDimSize = 9 9\nElementType = MET_UCHAR\nElementDataFile = LOCAL\n")
    (d / "b.mha").write_bytes(b"\0" * 100)
    (d / "a.xyz").write_bytes(b"")
    (d / "a.tif").write_bytes(b"II*\0junk")


def test_damaged_files(data, tmp_path):
    damaged(tmp_path, data)
    for f in tmp_path.iterdir():
        with pytest.raises(ValueError):
            read_volume(f)
    with pytest.raises(FileNotFoundError):
        read_volume(tmp_path / "missing.nii")
