"""Formats that need a reader library, folders, and files that hold several channels, times or images."""

import gzip
import struct
import zipfile

import numpy as np
import pytest
import tifffile

import vascgraph
from vascgraph import ChoiceNeeded, read_volume
from vascgraph.readers import base
from vascgraph.readers.base import top_side

SPACING = (0.5, 0.65, 2.0)


@pytest.fixture(scope="module")
def vox():
    """A volume whose three sides differ and whose voxels are all distinct enough to show a mix-up."""
    return np.random.default_rng(0).integers(0, 60000, (11, 14, 17)).astype("u2")


def check(v, vox, spacing=SPACING, unit="um"):
    np.testing.assert_array_equal(np.asarray(v.data), vox)
    if spacing is None:
        assert v.spacing is None
    else:
        assert v.spacing == pytest.approx(spacing, rel=1e-5)
        assert v.unit == unit


# --- TIFF


def test_ome_tiff(vox, tmp_path):
    f = tmp_path / "a.ome.tif"
    size = dict(PhysicalSizeX=0.5, PhysicalSizeY=0.65, PhysicalSizeZ=2.0)
    tifffile.imwrite(f, vox, metadata=dict(axes="ZYX", **size))
    check(read_volume(f), vox)
    two = np.stack([vox, vox // 2], 1)
    for pack in (None, "lzw"):
        f = tmp_path / f"two-{pack}.ome.tif"  # Windows cannot replace a file that is still open
        names = dict(Channel=dict(Name=["nuclei", "vessels"]))
        tifffile.imwrite(f, two, compression=pack, metadata=dict(axes="ZCYX", **size, **names))
        with pytest.raises(ChoiceNeeded, match="0: nuclei; 1: vessels") as e:
            read_volume(f)
        assert e.value.option == "channel" and e.value.choices == ["nuclei", "vessels"]
        check(read_volume(f, channel="vessels"), vox // 2)
        check(read_volume(f, channel=0), vox)
        with pytest.raises(ValueError, match="no channel"):
            read_volume(f, channel=2)
        with pytest.raises(ValueError, match="no channel"):
            read_volume(f, channel="bone")


def test_time_is_not_depth(vox, tmp_path):
    f = tmp_path / "a.ome.tif"
    tifffile.imwrite(f, vox, metadata=dict(axes="TYX"))
    with pytest.raises(ValueError, match="flat image|time points"):
        read_volume(f)
    check(read_volume(f, time="z"), vox, None)


def test_impossible_spacing_is_ignored(vox, tmp_path):
    f = tmp_path / "a.tif"
    meta = dict(axes="ZYX", spacing=0.0001, unit="um")
    tifffile.imwrite(f, vox, imagej=True, resolution=(1, 1), metadata=meta)
    with pytest.warns(UserWarning, match="cannot be right"):
        check(read_volume(f), vox, None)


def test_lzw_and_bigtiff(vox, tmp_path):
    f = tmp_path / "a.tif"
    tifffile.imwrite(f, vox, compression="lzw", predictor=True, photometric="minisblack")
    check(read_volume(f), vox, None)
    tifffile.imwrite(f, vox, bigtiff=True, tile=(16, 16), photometric="minisblack")
    check(read_volume(f), vox, None)


def test_flat_image(vox, tmp_path):
    tifffile.imwrite(tmp_path / "a.tif", vox[0])
    with pytest.raises(ValueError, match="folder that holds all slices"):
        read_volume(tmp_path / "a.tif")


# --- folders and ZIP files


def slices(folder, vox, kind="tif", first=8):
    import imagecodecs

    folder.mkdir(exist_ok=True)
    for k, a in enumerate(
        np.ascontiguousarray(vox), first
    ):  # slice_8 to slice_18: names do not sort by themselves
        f = folder / f"slice_{k}.{kind}"
        if kind == "tif":
            tifffile.imwrite(f, a)
        elif kind == "png":
            f.write_bytes(imagecodecs.png_encode(a))
        elif kind == "jp2":
            f.write_bytes(imagecodecs.jpeg2k_encode(a, level=0, reversible=True))
        elif kind == "bmp":
            f.write_bytes(imagecodecs.bmp_encode(a.astype("u1")))


@pytest.mark.parametrize("kind", ["tif", "png", "jp2", "bmp"])
def test_folder_of_slices(kind, vox, tmp_path):
    want = vox % 251 if kind == "bmp" else vox
    slices(tmp_path / "s", want, kind)
    check(read_volume(tmp_path / "s"), want, None)
    with zipfile.ZipFile(tmp_path / "s.zip", "w") as z:
        for f in (tmp_path / "s").iterdir():
            z.write(f, f"inside/{f.name}")
    v = read_volume(tmp_path / "s.zip")
    check(v, want, None)
    assert v.name == "s.zip"


def test_skyscan_log(vox, tmp_path):
    slices(tmp_path / "s", vox % 251, "bmp")
    (tmp_path / "s" / "scan.log").write_text(
        "[Acquisition]\nImage Pixel Size (um)=9.5\n[Reconstruction]\nPixel Size (um)=7.25\n"
    )
    check(read_volume(tmp_path / "s"), vox % 251, (7.25, 7.25, 7.25))


def test_folder_with_two_runs(vox, tmp_path):
    for c in (1, 2):
        for k, a in enumerate(vox):
            tifffile.imwrite(tmp_path / f"c{c}_z{k}.tif", a // c)
    with pytest.raises(ChoiceNeeded, match="image="):
        read_volume(tmp_path)
    check(read_volume(tmp_path, image=1), vox // 2, None)


def test_slices_that_differ(vox, tmp_path):
    slices(tmp_path / "s", vox)
    tifffile.imwrite(tmp_path / "s" / "slice_12.tif", vox[0, :5])
    with pytest.raises(ValueError, match="slice_12"):
        read_volume(tmp_path / "s")


def test_zip_of_one_volume(vox, tmp_path, monkeypatch):
    import gc
    import tempfile

    (tmp_path / "t").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "t"))
    head = "ObjectType = Image\nNDims = 3\nDimSize = 17 14 11\nElementSpacing = 0.5 0.65 2\nElementType = MET_USHORT\n"
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        z.writestr("a.mhd", head + "ElementDataFile = a.raw\n")
        z.writestr("a.raw", vox.tobytes())
    v = read_volume(tmp_path / "a.zip")
    check(v, vox, unit="mm")
    assert len(list((tmp_path / "t").iterdir())) == 1
    del v
    gc.collect()
    assert not list((tmp_path / "t").iterdir())
    (tmp_path / "bad.zip").write_bytes((tmp_path / "a.zip").read_bytes()[:800])
    with pytest.raises(ValueError):
        read_volume(tmp_path / "bad.zip")
    assert not list((tmp_path / "t").iterdir())


def test_empty_folder(tmp_path):
    with pytest.raises(ValueError, match="no volume"):
        read_volume(tmp_path)


# --- DICOM


def write_dicom(
    folder, vox, tilt=0.0, skip=(), phases=1, slope=1, series="1.2.3", tag="", pack=None, description="CTA"
):
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian

    folder.mkdir(exist_ok=True)
    names = np.random.default_rng(1).permutation(len(vox) * phases)  # file names say nothing about the order
    for t in range(phases):
        for k, a in enumerate(vox):
            if k in skip:
                continue
            d = Dataset()
            d.file_meta = FileMetaDataset()
            d.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
            d.file_meta.MediaStorageSOPClassUID = d.SOPClassUID = CTImageStorage
            d.file_meta.MediaStorageSOPInstanceUID = d.SOPInstanceUID = f"{series}.{t + 1}.{k + 1}"
            d.SeriesInstanceUID, d.SeriesDescription, d.InstanceNumber = series, description, 100 - k
            d.ImagePositionPatient = [-10, 5 + tilt * k, 30 + 2 * k]
            d.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
            d.PixelSpacing, d.SliceThickness = [0.65, 0.5], 5
            d.Rows, d.Columns = a.shape
            d.SamplesPerPixel, d.PhotometricInterpretation = 1, "MONOCHROME2"
            d.BitsAllocated, d.BitsStored, d.HighBit, d.PixelRepresentation = 16, 16, 15, 0
            d.RescaleSlope, d.RescaleIntercept, d.TemporalPositionIdentifier = (
                slope,
                -1024 if slope != 1 else 0,
                t + 1,
            )
            d.PixelData = (a // (t + 1)).astype("<u2").tobytes()
            if pack:
                d.compress(pack)
            f = folder / f"IM{tag}{names[t * len(vox) + k]:04d}"
            pydicom.dcmwrite(f, d, enforce_file_format=True)


def test_dicom_folder(vox, tmp_path):
    write_dicom(tmp_path / "d", vox)
    (tmp_path / "d" / "notes.txt").write_text("hello")
    check(read_volume(tmp_path / "d"), vox, unit="mm")
    with pytest.raises(ValueError, match="single slice"):
        read_volume(next(tmp_path.glob("d/IM*")))


def test_dicom_values(vox, tmp_path):
    write_dicom(tmp_path / "d", vox % 1000, slope=2)
    v = read_volume(tmp_path / "d")
    check(v, (vox % 1000).astype("i4") * 2 - 1024, unit="mm")


def test_dicom_compressed(vox, tmp_path):
    from pydicom.uid import RLELossless

    write_dicom(tmp_path / "d", vox, pack=RLELossless)
    check(read_volume(tmp_path / "d"), vox, unit="mm")


def test_dicom_missing_slices(vox, tmp_path):
    write_dicom(tmp_path / "d", vox, skip=(4, 5))
    with pytest.warns(UserWarning, match="2 of 11 slices are missing"):
        v = read_volume(tmp_path / "d")
    filled = vox.copy()
    filled[4:6] = vox[3]
    check(v, filled, unit="mm")


def test_dicom_tilt(vox, tmp_path):
    write_dicom(tmp_path / "d", vox, tilt=0.7)
    with pytest.warns(UserWarning, match="tilt"):
        read_volume(tmp_path / "d")


def test_dicom_phases_and_series(vox, tmp_path):
    write_dicom(tmp_path / "d", vox, phases=3)
    with pytest.raises(ChoiceNeeded, match="3 time points"):
        read_volume(tmp_path / "d")
    check(read_volume(tmp_path / "d", time=2), vox // 3, unit="mm")
    write_dicom(tmp_path / "e", vox)
    write_dicom(tmp_path / "e", vox // 7, series="1.2.4", tag="b", description="late")
    with pytest.raises(ChoiceNeeded, match="late, 11 slices"):
        read_volume(tmp_path / "e")
    check(read_volume(tmp_path / "e", image="late, 11 slices"), vox // 7, unit="mm")


def test_dicom_one_file_with_all_frames(vox, tmp_path):
    from pydicom.dataset import Dataset
    from pydicom.sequence import Sequence

    write_dicom(tmp_path / "d", vox[:1])
    import pydicom

    d = pydicom.dcmread(next((tmp_path / "d").iterdir()))
    order = np.random.default_rng(3).permutation(len(vox))
    d.NumberOfFrames, d.PixelData = len(vox), vox[order].astype("<u2").tobytes()
    for name in ("ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing"):
        delattr(d, name)

    def group(**items):
        out = Dataset()
        for k, value in items.items():
            inner = Dataset()
            for a, b in value.items():
                setattr(inner, a, b)
            setattr(out, k, Sequence([inner]))
        return out

    d.SharedFunctionalGroupsSequence = Sequence(
        [
            group(
                PixelMeasuresSequence=dict(PixelSpacing=[0.65, 0.5]),
                PlaneOrientationSequence=dict(ImageOrientationPatient=[1, 0, 0, 0, 1, 0]),
            )
        ]
    )
    d.PerFrameFunctionalGroupsSequence = Sequence(
        [group(PlanePositionSequence=dict(ImagePositionPatient=[0, 0, 2.0 * int(k)])) for k in order]
    )
    d.save_as(tmp_path / "all.dcm")
    check(read_volume(tmp_path / "all.dcm"), vox, unit="mm")


# --- array files


def write_zarr(path, vox, version, zipped=False):
    zarr = pytest.importorskip("zarr")
    if version == "0.5" and int(zarr.__version__.split(".")[0]) < 3:
        pytest.skip("needs zarr 3")
    new = {} if int(zarr.__version__.split(".")[0]) < 3 else dict(zarr_format=3 if version == "0.5" else 2)
    store = zarr.storage.ZipStore(str(path), mode="w") if zipped else str(path)
    g = zarr.open_group(store, mode="w", **new)
    make = getattr(g, "create_array", None) or g.create_dataset  # zarr 3 and 2
    data = np.stack([vox, vox // 2])
    for k, step in enumerate((1, 2)):
        part = data[:, :, ::step, ::step]
        a = make(str(k), shape=part.shape, chunks=(1, 4, 5, 6), dtype="u2")
        a[:] = part
    axes = [dict(name="c", type="channel")] + [dict(name=a, type="space", unit="micrometer") for a in "zyx"]
    levels = [
        dict(path=str(k), coordinateTransformations=[dict(type="scale", scale=[1, 2.0, 0.65 * s, 0.5 * s])])
        for k, s in enumerate((1, 2))
    ]
    about = dict(
        multiscales=[dict(axes=axes, datasets=levels)],
        omero=dict(channels=[dict(label="a"), dict(label="b")]),
    )
    g.attrs.update(dict(ome=dict(version="0.5", **about)) if version == "0.5" else about)
    if zipped:
        store.close()


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("version", ["0.4", "0.5"])
def test_ome_zarr(version, vox, tmp_path):
    f = tmp_path / "a.ome.zarr"
    write_zarr(f, vox, version)
    with pytest.raises(ChoiceNeeded, match="0: a; 1: b"):
        read_volume(f)
    check(read_volume(f, channel="b"), vox // 2)
    check(read_volume(f, channel=0, level=1), vox[:, ::2, ::2], (1.0, 1.3, 2.0))
    with pytest.raises(ValueError, match="level"):
        read_volume(f, channel=0, level=2)
    with zipfile.ZipFile(tmp_path / "in.zip", "w") as z:
        for p in f.rglob("*"):
            z.write(p, p.relative_to(tmp_path))
    check(read_volume(tmp_path / "in.zip", channel=0), vox)
    write_zarr(tmp_path / "a.ozx", vox, version, zipped=True)
    check(read_volume(tmp_path / "a.ozx", channel=0), vox)


def test_imaris(vox, tmp_path):
    h5py = pytest.importorskip("h5py")

    def letters(text):
        return np.frombuffer(str(text).encode(), "S1")

    with h5py.File(tmp_path / "a.ims", "w") as f:
        image = f.create_group("DataSetInfo/Image")
        for k, (n, s) in enumerate(zip(vox.shape[::-1], SPACING, strict=True)):
            image.attrs[f"ExtMin{k}"], image.attrs[f"ExtMax{k}"] = letters(10), letters(10 + n * s)
        image.attrs["Unit"] = letters("um")
        for c in (0, 1):
            f.create_group(f"DataSetInfo/Channel {c}").attrs["Name"] = letters(f"dye{c}")
            g = f.create_group(f"DataSet/ResolutionLevel 0/TimePoint 0/Channel {c}")
            for a, n in zip("ZYX", vox.shape, strict=True):
                g.attrs[f"ImageSize{a}"] = letters(n)
            padded = np.zeros((16, 16, 32), "u2")
            padded[:11, :14, :17] = vox // (c + 1)
            g.create_dataset("Data", data=padded, chunks=(8, 8, 8), compression="gzip")
    with pytest.raises(ChoiceNeeded, match="dye0"):
        read_volume(tmp_path / "a.ims")
    check(read_volume(tmp_path / "a.ims", channel="dye1"), vox // 2)


def test_hdf5(vox, tmp_path):
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f["table"] = np.zeros((5, 5))
        d = f.create_dataset("exchange/data", data=vox, chunks=True, compression="gzip")
        d.attrs["element_size_um"] = SPACING[::-1]
    check(read_volume(tmp_path / "a.h5"), vox)
    with h5py.File(tmp_path / "a.h5", "a") as f:
        f["mask"] = vox > 9
    with pytest.raises(ChoiceNeeded, match="exchange/data; 1: mask"):
        read_volume(tmp_path / "a.h5")
    check(read_volume(tmp_path / "a.h5", image="mask"), vox > 9, None)


def test_hdf5_of_known_programs(vox, tmp_path):
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "ilastik.h5", "w") as f:
        d = f.create_dataset("exported_data", data=np.stack([vox.T, vox.T // 2]))
        d.attrs["axistags"] = (
            '{"axes": [{"key": "c", "typeFlags": 1}, {"key": "x"}, {"key": "y"}, {"key": "z"}]}'
        )
    check(read_volume(tmp_path / "ilastik.h5", channel=1), vox // 2, None)
    with h5py.File(tmp_path / "viewer.h5", "w") as f:  # BigDataViewer: unsigned voxels under a signed type
        f["t00000/s00/0/cells"] = vox.view("i2")
        f["t00000/s00/1/cells"] = vox[:, ::2, ::2].view("i2")
        f["s00/resolutions"] = np.ones((2, 3))
    check(read_volume(tmp_path / "viewer.h5"), vox, None)


def test_matlab(vox, tmp_path):
    io = pytest.importorskip("scipy.io")
    h5py = pytest.importorskip("h5py")
    in_matlab = vox.transpose(1, 2, 0)  # rows, columns, slices
    io.savemat(tmp_path / "a.mat", dict(angio=in_matlab, note="hi", flat=np.zeros((3, 3))))
    check(read_volume(tmp_path / "a.mat"), vox, None)
    with h5py.File(tmp_path / "b.mat", "w", userblock_size=512) as f:
        f["angio"] = in_matlab.transpose()  # version 7.3 stores the axes in reverse
    raw = bytearray((tmp_path / "b.mat").read_bytes())
    raw[:19] = b"MATLAB 7.3 MAT-file"
    (tmp_path / "b.mat").write_bytes(raw)
    check(read_volume(tmp_path / "b.mat"), vox, None)


def test_numpy(vox, tmp_path):
    np.save(tmp_path / "a.npy", vox)
    v = read_volume(tmp_path / "a.npy")
    check(v, vox, None)
    assert v._file  # read block by block, straight from the file
    with open(v._file[0], "rb") as f:
        f.seek(v._file[1])
        assert f.read(vox.nbytes) == vox.tobytes()
    np.save(tmp_path / "f.npy", np.asfortranarray(vox))
    check(read_volume(tmp_path / "f.npy"), vox, None)
    np.savez_compressed(tmp_path / "a.npz", a=vox, b=vox // 2, n=3)
    check(read_volume(tmp_path / "a.npz", image="b"), vox // 2, None)
    np.save(tmp_path / "o.npy", np.array([{}]), allow_pickle=True)
    with pytest.raises(ValueError):
        read_volume(tmp_path / "o.npy")


def test_minc(vox, tmp_path):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("nibabel")
    with h5py.File(tmp_path / "a.mnc", "w") as f:
        for a, n, s in zip("zyx", vox.shape, SPACING[::-1], strict=True):
            d = f.create_dataset(f"minc-2.0/dimensions/{a}space", data=0)
            d.attrs.update(dict(length=n, step=s, start=0.0, spacing=np.bytes_("regular__")))
        g = f.create_group("minc-2.0/image/0")
        d = g.create_dataset("image", data=vox)
        d.attrs["dimorder"], d.attrs["valid_range"] = (
            np.bytes_("zspace,yspace,xspace"),
            np.array([0.0, 65535.0]),
        )
        for k, value in (("image-min", 0.0), ("image-max", 65535.0)):
            g.create_dataset(k, data=np.full(vox.shape[0], value)).attrs["dimorder"] = np.bytes_("zspace")
    v = read_volume(tmp_path / "a.mnc")
    np.testing.assert_allclose(v.data, vox, atol=0.01)
    assert v.spacing == pytest.approx(SPACING) and v.unit == "mm"


# --- files with a plain header


def test_nifti_with_several_volumes(vox, tmp_path):
    h = bytearray(352)
    struct.pack_into("<i", h, 0, 348)
    struct.pack_into("<8h", h, 40, 5, 17, 14, 11, 3, 2, 1, 1)
    struct.pack_into("<h", h, 70, 512)
    struct.pack_into("<4f", h, 76, 1, *SPACING)
    struct.pack_into("<f", h, 108, 352)
    h[123], h[344:348] = 3, b"n+1\0"
    raw = bytes(h) + b"".join((vox // (1 + t + 3 * c)).tobytes() for c in range(2) for t in range(3))
    (tmp_path / "a.nii").write_bytes(raw)
    (tmp_path / "a.nii.gz").write_bytes(gzip.compress(raw))
    for f in ("a.nii", "a.nii.gz"):
        with pytest.raises(ChoiceNeeded):
            read_volume(tmp_path / f, channel=1)
        check(read_volume(tmp_path / f, channel=1, time=1), vox // 5)


def test_nifti_with_scaled_values(vox, tmp_path):
    h = bytearray(352)
    struct.pack_into("<i", h, 0, 348)
    struct.pack_into("<8h", h, 40, 3, 17, 14, 11, 1, 1, 1, 1)
    struct.pack_into("<h", h, 70, 512)
    struct.pack_into("<8f", h, 76, 1, *SPACING, 0, 0, 0, 0)
    h[123], h[344:348] = 3, b"n+1\0"
    scales = ((0.5, 50, vox * 0.5 + 50), (0, 7, vox), (np.nan, np.nan, vox))
    for slope, zero, expected in scales:
        struct.pack_into("<3f", h, 108, 352, slope, zero)
        (tmp_path / "a.nii").write_bytes(bytes(h) + vox.tobytes())
        np.testing.assert_allclose(read_volume(tmp_path / "a.nii").data, expected)


def test_nifti2_and_analyze(vox, tmp_path):
    h = bytearray(544)
    struct.pack_into("<i8s", h, 0, 540, b"n+2\0\r\n\x1a\n")
    struct.pack_into("<h", h, 12, 512)
    struct.pack_into("<8q", h, 16, 3, 17, 14, 11, 1, 1, 1, 1)
    struct.pack_into("<4d", h, 104, 1, *SPACING)
    struct.pack_into("<q", h, 168, 544)
    struct.pack_into("<i", h, 500, 3)
    (tmp_path / "a.nii").write_bytes(bytes(h) + vox.tobytes())
    check(read_volume(tmp_path / "a.nii"), vox)
    h = bytearray(348)
    struct.pack_into(">i", h, 0, 348)
    struct.pack_into(">5h", h, 40, 4, 17, 14, 11, 1)
    struct.pack_into(">3h", h, 50, 1, 1, 1)
    struct.pack_into(">h", h, 70, 4)
    struct.pack_into(">4f", h, 76, 0, *SPACING)
    (tmp_path / "b.hdr").write_bytes(h)
    with pytest.raises(FileNotFoundError, match="b.img"):
        read_volume(tmp_path / "b.hdr")
    (tmp_path / "b.img").write_bytes((vox // 2).astype(">i2").tobytes())
    for f in ("b.hdr", "b.img"):
        check(read_volume(tmp_path / f), vox // 2, unit="mm")


def test_freesurfer(vox, tmp_path):
    h = bytearray(284)
    struct.pack_into(">6i", h, 0, 1, 17, 14, 11, 1, 3)
    struct.pack_into(">h3f", h, 28, 1, *SPACING)
    raw = bytes(h) + vox.astype(">f4").tobytes()
    (tmp_path / "a.mgh").write_bytes(raw)
    (tmp_path / "a.mgz").write_bytes(gzip.compress(raw))
    for f in ("a.mgh", "a.mgz"):
        check(read_volume(tmp_path / f), vox, unit="mm")


def test_side_that_is_on_top(vox, tmp_path):
    """The head for a scan of a body, and the first slice for a microscope."""
    nibabel = pytest.importorskip("nibabel")

    def top(name):
        v = read_volume(tmp_path / name)
        return top_side(v._head, v.unit, v.data.shape[0] * v.spacing[2])

    def nifti(steps, unit="mm"):
        place = np.eye(4)
        place[:3, :3] = steps
        image = nibabel.Nifti1Image(vox.T, place)
        image.header.set_xyzt_units(unit)
        image.header.set_sform(place, 1)
        nibabel.save(image, tmp_path / "a.nii")
        return top("a.nii")

    assert nifti(np.diag((0.5, 0.5, 4))) == "z+"
    assert nifti(np.diag((0.5, 0.5, 1))) == "z-"  # a plain place and 11 mm
    assert nifti(np.diag((-0.5, -0.5, -4))) == "z-"
    assert nifti([[-1, 0, 0], [0, 0, 1], [0, -1, 0]]) == "y-"  # cut from ear to ear
    c, s = np.cos(0.35), np.sin(0.35)
    tilted = np.array([[1, 0, 0], [0, -s, c], [0, -c, -s]])
    assert nifti(tilted * (0.5, 0.5, 5)) == "y-"  # thick slices
    assert nifti(np.diag((-1, -1, 1))) == "z+"
    assert nifti(np.diag((-0.001, -0.001, 0.002))) == "z-"  # as ITK writes the stack of a microscope
    assert nifti(np.diag((1, 1, 4)), "micron") == "z-"

    h = bytearray(284)
    struct.pack_into(">6i", h, 0, 1, 17, 14, 11, 1, 3)
    struct.pack_into(">h3f", h, 28, 0, *SPACING)
    (tmp_path / "a.mgh").write_bytes(bytes(h) + vox.astype(">f4").tobytes())
    assert top("a.mgh") == "y-"
    struct.pack_into(">h3f9f", h, 28, 1, 1, 1, 1, -1, 0, 0, 0, 1, 0, 0, 0, 1)
    (tmp_path / "a.mgh").write_bytes(bytes(h) + vox.astype(">f4").tobytes())
    assert top("a.mgh") == "z+"

    head = "NRRD0004\ntype: uint16\ndimension: 3\nsizes: 17 14 11\nencoding: raw\nendian: little\n"
    for space, steps, side in (
        ("space: left-posterior-superior", "(1,0,0) (0,0,-1) (0,1,0)", "y-"),
        ("space: LPS", "(1,0,0) (0,1,0) (0,0,3)", "z+"),
        ("space dimension: 3", "(1,0,0) (0,0,-1) (0,1,0)", "z-"),
    ):
        text = f"{head}{space}\nspace directions: {steps}\n\n"
        (tmp_path / "a.nrrd").write_bytes(text.encode() + vox.astype("<u2").tobytes())
        assert top("a.nrrd") == side

    text = "ObjectType = Image\nNDims = 3\nDimSize = 17 14 11\nElementSpacing = 1 1 1\nOffset = 5 5 5\n"
    text += "TransformMatrix = 1 0 0 0 0 -1 0 1 0\nElementType = MET_USHORT\nElementDataFile = LOCAL\n"
    (tmp_path / "a.mha").write_bytes(text.encode() + vox.astype("<u2").tobytes())
    assert top("a.mha") == "y-"


def test_scanco(vox, tmp_path):
    n = [0] * 128
    n[11:14], n[14:17], n[127] = vox.shape[::-1], [17 * 8, 14 * 9, 11 * 10], 2
    head = bytearray(struct.pack("<128i", *n))
    head[:16] = b"CTDATA-HEADER_V1"
    (tmp_path / "A.ISQ").write_bytes(bytes(head) + b"\0" * 1024 + (vox // 2).astype("<i2").tobytes())
    check(read_volume(tmp_path / "A.ISQ"), vox // 2, (8, 9, 10))


def amira(vox, packing):
    import zlib

    code, dtype = ("ushort", "<u2") if packing != "HxByteRLE" else ("byte", "u1")
    raw = vox.astype(dtype).tobytes()
    if packing == "HxZip":
        raw = zlib.compress(raw)
    elif packing == "HxByteRLE":  # both kinds of runs
        out, k = b"", 0
        while k < len(raw):
            n = 1
            while n < 127 and k + n < len(raw) and raw[k + n] == raw[k]:
                n += 1
            if n > 1:
                out += bytes([n, raw[k]])
            else:
                out += bytes([129, raw[k]])
            k += n
        raw = out
    elif packing == "ASCII":
        raw = "\n".join(map(str, vox.reshape(-1))).encode()
    kind = "ASCII 2.0" if packing == "ASCII" else "BINARY-LITTLE-ENDIAN 2.1"
    box = " ".join(f"5 {5 + (n - 1) * s}" for n, s in zip(vox.shape[::-1], SPACING, strict=True))
    how = f"({packing},{len(raw)})" if packing.startswith("Hx") else ""
    return (
        (
            f'# AmiraMesh {kind}\n\ndefine Lattice 17 14 11\n\nParameters {{\n    Units {{\n        Coordinates "µm"\n'
            f'    }}\n    BoundingBox {box},\n    CoordType "uniform"\n}}\n\nLattice {{ {code} Data }} @1{how}\n\n'
            "# Data section follows\n@1\n"
        ).encode("latin-1")
        + raw
        + b"\n"
    )


@pytest.mark.parametrize("packing", ["", "HxZip", "HxByteRLE", "ASCII"])
def test_amira(packing, vox, tmp_path):
    v = vox % 5 if packing == "HxByteRLE" else vox
    (tmp_path / "a.am").write_bytes(amira(v, packing))
    check(read_volume(tmp_path / "a.am"), v)


@pytest.mark.parametrize("mode", ["Appended", "AppendedBase64", "Binary", "Ascii"])
@pytest.mark.parametrize("packed", [True, False])
def test_vtk_xml(mode, packed, vox, tmp_path):
    vtk = pytest.importorskip("vtk")
    w = vtk.vtkXMLImageDataWriter()
    w.SetFileName(str(tmp_path / "a.vti"))
    w.SetInputData(vtk_image(vtk, vox))
    getattr(w, f"SetDataModeTo{mode.replace('Base64', '')}")()
    w.SetEncodeAppendedData(mode == "AppendedBase64")
    if not packed:
        w.SetCompressorTypeToNone()
    else:
        w.SetCompressorTypeToZLib()
    w.Write()
    check(read_volume(tmp_path / "a.vti"), vox, unit="unit")


@pytest.mark.parametrize("binary", [True, False])
def test_vtk_legacy(binary, vox, tmp_path):
    vtk = pytest.importorskip("vtk")
    w = vtk.vtkStructuredPointsWriter()
    w.SetFileName(str(tmp_path / "a.vtk"))
    w.SetInputData(vtk_image(vtk, vox))
    w.SetFileTypeToBinary() if binary else w.SetFileTypeToASCII()
    w.Write()
    check(read_volume(tmp_path / "a.vtk"), vox, unit="unit")


def vtk_image(vtk, vox):
    from vtk.util.numpy_support import numpy_to_vtk

    image = vtk.vtkImageData()
    image.SetDimensions(*vox.shape[::-1])
    image.SetSpacing(*SPACING)
    a = numpy_to_vtk(vox.reshape(-1), deep=True)
    a.SetName("density")
    image.GetPointData().SetScalars(a)
    return image


# --- large volumes and wrong choices


def test_large_volumes_go_to_a_file(vox, tmp_path, monkeypatch):
    h5py = pytest.importorskip("h5py")
    monkeypatch.setattr(base, "_IN_MEMORY", 100)
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f.create_dataset("v", data=vox, chunks=(3, 5, 5))
    v = read_volume(tmp_path / "a.h5")
    check(v, vox, None)
    assert v._file and v._file[1] == 0
    assert np.fromfile(v._file[0], "u2").tobytes() == vox.tobytes()

    class Full:
        free = 10

    monkeypatch.setattr(base.shutil, "disk_usage", lambda _: Full)
    with pytest.raises(OSError, match="temporary space"):
        read_volume(tmp_path / "a.h5")


def test_choice_that_does_not_apply(vox, tmp_path):
    np.save(tmp_path / "a.npy", vox)
    for option in ("channel", "time", "image", "level"):
        with pytest.raises(ValueError, match="does not"):
            read_volume(tmp_path / "a.npy", **{option: 1})


def test_same_graph_from_every_kind(tree, graph, tmp_path):
    v = tree[0].astype("u1")
    slices(tmp_path / "s", v * 200, "png")
    np.save(tmp_path / "a.npy", np.asfortranarray(v))
    for f in ("s", "a.npy"):
        g = vascgraph.extract(read_volume(tmp_path / f), spacing=(1, 1, 1))
        np.testing.assert_array_equal(g.positions, graph.positions)


@pytest.mark.parametrize(
    "name",
    [
        "a.czi",
        "a.nd2",
        "a.lif",
        "a.oir",
        "a.oib",
        "a.ims",
        "a.h5",
        "a.mat",
        "a.npy",
        "a.npz",
        "a.mnc",
        "a.am",
        "a.isq",
        "a.vti",
        "a.vtk",
        "a.mgz",
        "a.dcm",
        "a.ozx",
        "a.zip",
        "a.lsm",
    ],
)
def test_damaged(name, tmp_path):
    for junk in (b"", b"abc", bytes(range(256)) * 8):
        (tmp_path / name).write_bytes(junk)
        with pytest.raises((ValueError, ImportError)):
            read_volume(tmp_path / name)
