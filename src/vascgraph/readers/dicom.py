"""DICOM: one file, or a folder or ZIP file with one file for each slice."""

from __future__ import annotations

import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .base import Slices, Volume, build, needs

_OTHER = (".tif", ".tiff", ".png", ".bmp", ".jpg", ".jpeg", ".jp2", ".txt", ".csv", ".json", ".xml", ".log")


def is_dicom(path: Path) -> bool:
    with open(path, "rb") as f:
        return f.read(132)[128:] == b"DICM"


def dicom_files(folder: Path) -> list[Path]:
    """All DICOM files below a folder. Many have no ending."""
    found = []
    for p in sorted(folder.rglob("*")):
        if (
            not p.is_file()
            or p.name.startswith(".")
            or p.name.upper() == "DICOMDIR"
            or p.suffix.lower() in _OTHER
        ):
            continue
        if p.suffix.lower() in (".dcm", ".ima") or is_dicom(p):
            found.append(p)
    return found


@dataclass
class _Frame:
    file: Path
    number: int  # frame within the file
    order: float  # used when positions are missing
    position: np.ndarray | None
    axes: np.ndarray | None  # directions of a row and of a column
    pixel: tuple[float, float] | None  # x, y
    step: float | None
    slope: float
    offset: float
    segment: str
    moment: float


def _first(name, *items):
    """An element from the first of several functional groups, or from the file itself, that has it."""
    for item in items:
        if item is not None and item.get(name) not in (None, ""):
            return item.get(name)
    return None


def _group(d, k, name):
    """A functional group of frame k, or the one shared by all frames."""
    for source in (
        d.PerFrameFunctionalGroupsSequence[k] if "PerFrameFunctionalGroupsSequence" in d else None,
        d.SharedFunctionalGroupsSequence[0] if d.get("SharedFunctionalGroupsSequence") else None,
    ):
        if source is not None and source.get(name):
            return source.get(name)[0]
    return None


def _frames(path, d) -> list[_Frame]:
    out = []
    labels = {s.SegmentNumber: str(s.get("SegmentLabel", "")) for s in d.get("SegmentSequence", ())}
    for k in range(int(d.get("NumberOfFrames") or 1)):
        position = _first("ImagePositionPatient", _group(d, k, "PlanePositionSequence"), d)
        axes = _first("ImageOrientationPatient", _group(d, k, "PlaneOrientationSequence"), d)
        measures = _group(d, k, "PixelMeasuresSequence")
        pixel = _first("PixelSpacing", measures, d)
        step = _first("SpacingBetweenSlices", measures, d)
        value = _group(d, k, "PixelValueTransformationSequence")
        segment = _group(d, k, "SegmentIdentificationSequence")
        segment = int(segment.ReferencedSegmentNumber) if segment is not None else 0
        content = _group(d, k, "FrameContentSequence")
        moment = _first("TemporalPositionIndex", content) or _first("TemporalPositionIdentifier", d)
        if int(d.get("NumberOfFrames") or 1) > 1 and "PerFrameFunctionalGroupsSequence" not in d:
            position = None  # one position for all frames says nothing about each
        out.append(
            _Frame(
                path, k, float(d.get("InstanceNumber") or 0) + k,
                None if position is None else np.array(position, float),
                None if axes is None else np.array(axes, float).reshape(2, 3),
                None if pixel is None else (float(pixel[1]), float(pixel[0])),
                None if step is None else abs(float(step)),
                float(_first("RescaleSlope", value, d) or 1), float(_first("RescaleIntercept", value, d) or 0),
                f"{segment} {labels.get(segment, '')}".strip() if segment else "",
                float(moment or 0),
            )
        )  # fmt: skip
    return out


def _pixels(d) -> np.ndarray:
    """All frames of a file, with axes frame, y, x. Packed ones are unpacked with imagecodecs."""
    n, shape = int(d.get("NumberOfFrames") or 1), (int(d.Rows), int(d.Columns))
    syntax = str(d.file_meta.TransferSyntaxUID)
    codecs = {
        "1.2.840.10008.1.2.4.50": "jpeg8", "1.2.840.10008.1.2.4.51": "jpeg", "1.2.840.10008.1.2.4.57": "ljpeg",
        "1.2.840.10008.1.2.4.70": "ljpeg", "1.2.840.10008.1.2.4.80": "jpegls", "1.2.840.10008.1.2.4.81": "jpegls",
        "1.2.840.10008.1.2.4.90": "jpeg2k", "1.2.840.10008.1.2.4.91": "jpeg2k", "1.2.840.10008.1.2.4.201": "jpeg2k",
        "1.2.840.10008.1.2.4.202": "jpeg2k", "1.2.840.10008.1.2.4.203": "jpeg2k",
    }  # fmt: skip
    if syntax not in codecs:
        return d.pixel_array.reshape(n, *shape)
    from pydicom.encaps import generate_frames

    decode = getattr(needs("imagecodecs", "this DICOM file"), f"{codecs[syntax]}_decode")
    out = np.stack([np.asarray(decode(frame)) for frame in generate_frames(d.PixelData, number_of_frames=n)])
    bits, stored = int(d.BitsAllocated), int(d.BitsStored)
    if (
        d.get("PixelRepresentation", 0) == 1 and out.dtype.kind == "u"
    ):  # the sign is in the highest stored bit
        out = out.astype("i4")
        out = np.where(out >= 1 << (stored - 1), out - (1 << stored), out)
    return out.astype(f"{'i' if d.get('PixelRepresentation', 0) else 'u'}{bits // 8}").reshape(n, *shape)


def _describe(d, frames) -> str:
    text = str(d.get("SeriesDescription") or d.get("ProtocolName") or d.get("Modality") or "series")
    return f"{text}, {len(frames)} slices"


def dicom(path, want, name="") -> Volume:
    """Read a DICOM file, or all files of a list. Slices are ordered by their place in the body."""
    pydicom = needs("pydicom", name or getattr(path, "name", "DICOM"))
    files = path if isinstance(path, list) else [path]
    name = name or files[0].name
    series, head = defaultdict(list), {}
    seen = set()
    for f in files:
        d = pydicom.dcmread(f, stop_before_pixels=True, force=f.suffix.lower() in (".dcm", ".ima"))
        if "Rows" not in d or "Columns" not in d or int(d.get("SamplesPerPixel", 1)) != 1:
            continue  # reports, directories and colour pictures
        uid = str(d.get("SOPInstanceUID", f))
        if uid in seen:
            continue
        seen.add(uid)
        for frame in _frames(f, d):
            # a series can hold a scout view in another direction, which is a volume of its own
            turn = () if frame.axes is None else tuple(np.round(frame.axes, 2).reshape(-1) + 0.0)
            key = (str(d.get("SeriesInstanceUID", "")), int(d.Rows), int(d.Columns), turn)
            series[key].append(frame)
            head.setdefault(key, d)
    stacks = [k for k in series if len(series[k]) > 1]
    if not stacks:
        if series:
            raise ValueError(f"{name} holds a single slice. Give the folder that holds all slices")
        raise ValueError(f"{name} holds no DICOM images")
    if len(stacks) > 1:
        key = stacks[want.pick("image", [_describe(head[k], series[k]) for k in stacks], name)]
    else:
        key = stacks[0]
    frames = series[key]

    segments = sorted({f.segment for f in frames})
    is_map = "SegmentSequence" in head[key]
    if len(segments) > 1:
        chosen = segments[want.pick("channel", segments, name)]
        frames = [f for f in frames if f.segment == chosen]

    placed = all(f.position is not None and f.axes is not None for f in frames)
    if placed:
        normal = np.cross(*frames[0].axes)
        place = [round(float(normal @ f.position), 3) for f in frames]
    else:
        place = [f.order for f in frames]
        if len(set(place)) < len(place):
            place = list(range(len(frames)))
    count = Counter(place)
    if max(count.values()) > 1:  # several images at each place: phases, echoes or time points
        moments = max(count.values())
        if set(count.values()) != {moments}:
            raise ValueError(
                f"{name} has {moments} images at some places and fewer at others, so its order is not clear"
            )
        t = want.pick("time", [""] * moments, name) if want.time != "z" else 0
        at = defaultdict(list)
        for p, f in zip(place, frames, strict=True):
            at[p].append(f)
        place = sorted(at)
        frames = [sorted(at[p], key=lambda f: (f.moment, f.order))[t] for p in place]
    order = np.argsort(place, kind="stable")
    frames, place = [frames[k] for k in order], np.array(place, float)[order]
    if len(frames) < 2:
        raise ValueError(f"{name} holds a single slice. Give the folder that holds all slices")

    step, rows = frames[0].step, list(range(len(frames)))
    if placed:
        gaps = np.diff(place)
        step = float(np.median(gaps))
        if is_map:
            step = frames[0].step or float(gaps.min())  # empty slices are often left out of a segmentation
        else:
            shift = frames[-1].position - frames[0].position
            aside = np.linalg.norm(shift - (normal @ shift) * normal)
            if aside > 2 * max(frames[0].pixel or (step, step)):
                warnings.warn(
                    f"{name} was scanned at a tilt: its slices are shifted sideways by {aside:.1f} mm in all, "
                    "so the vessels will look slanted",
                    stacklevel=2,
                )
        at = (place - place[0]) / step
        whole = np.round(at).astype(int)
        if len(set(whole)) == len(whole) and np.abs(at - whole).max() < 0.25 and whole[-1] < 20 * len(frames):
            rows = [-1] * (whole[-1] + 1)
            for k, w in enumerate(whole):
                rows[w] = k
            if not is_map and (lost := rows.count(-1)):
                warnings.warn(
                    f"{name}: {lost} of {len(rows)} slices are missing. Each gap repeats the slice before it",
                    stacklevel=2,
                )
                for w in range(1, len(rows)):
                    rows[w] = rows[w - 1] if rows[w] < 0 else rows[w]
        elif np.ptp(gaps) > 0.02 * step:
            warnings.warn(
                f"{name}: the slices are {gaps.min():g} to {gaps.max():g} mm apart; {step:g} mm is used for all",
                stacklevel=2,
            )
    pixel = frames[0].pixel
    spacing = None if pixel is None or step is None else (*pixel, step)

    # what the voxels stand for, such as Hounsfield units
    plain = all(f.slope == 1 and f.offset == 0 for f in frames)
    d = pydicom.dcmread(frames[0].file, force=True)
    stored = _pixels(d).dtype
    dtype = stored
    if not plain:
        whole = all(f.slope.is_integer() and f.offset.is_integer() for f in frames) and stored.kind in "iu"
        dtype = np.dtype("f4")
        if whole:
            top = 1 << int(d.get("BitsStored", 16))
            ends = [f.slope * v + f.offset for f in frames for v in (-top, top)]
            dtype = np.dtype("i2" if -32768 <= min(ends) and max(ends) <= 32767 else "i4")
    last = {}

    def get(z):
        if rows[z] < 0:
            return np.zeros((int(d.Rows), int(d.Columns)), dtype)
        f = frames[rows[z]]
        if f.file not in last:
            last.clear()
            full = pydicom.dcmread(f.file, force=True)
            last[f.file] = _pixels(full)
        v = last[f.file][f.number]
        return v if plain else (v * f.slope + f.offset).astype(dtype)

    source = Slices((len(rows), int(d.Rows), int(d.Columns)), dtype, get)
    v = build(name, source, "zyx", want, spacing, "mm")
    if placed:
        v._head = (*frames[0].axes[:, 2], normal[2])
    return v
