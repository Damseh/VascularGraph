"""Formats with a plain header and one block of voxels, read without other packages."""

from __future__ import annotations

import base64
import gzip
import math
import re
import struct
import xml.etree.ElementTree as ET
import zlib

import numpy as np

from .base import Volume, build, open_data, towards_head


def nifti(path, want) -> Volume:
    """NIfTI-1, NIfTI-2 and Analyze 7.5, as one file or as a .hdr and .img pair."""
    low = path.name.lower()
    header = voxels = path
    if ".nii" not in low:
        stem = path.name[: low.rindex(".hdr" if low.endswith(".hdr") else ".img")]
        beside = {p.name.lower(): p for p in path.parent.iterdir()}
        header = beside.get(f"{stem}.hdr".lower())
        voxels = next((beside[n] for e in (".img", ".img.gz") if (n := f"{stem}{e}".lower()) in beside), None)
        if header is None or voxels is None:
            raise FileNotFoundError(f"{path.name} needs both {stem}.hdr and {stem}.img in the same folder")
    with (gzip.open if header.name.lower().endswith(".gz") else open)(header, "rb") as f:
        h = f.read(540)
    if len(h) < 348:
        raise ValueError(f"{path.name} is not a NIfTI file")
    e, first = next(
        ((c, n) for c in "<>" if (n := struct.unpack(c + "i", h[:4])[0]) in (348, 540)), (None, 0)
    )
    if e is None:
        raise ValueError(f"{path.name} is not a NIfTI or Analyze file")
    single = header == voxels
    if first == 540:
        magic, dim = h[4:7], struct.unpack(e + "8q", h[16:80])
        code = struct.unpack(e + "h", h[12:14])[0]
        spacing, offset = struct.unpack(e + "3d", h[112:136]), struct.unpack(e + "q", h[168:176])[0]
        units = struct.unpack(e + "i", h[500:504])[0]
        slope, zero = struct.unpack(e + "2d", h[176:192])
    else:
        magic, dim = h[344:347], struct.unpack(e + "8h", h[40:56])
        code = struct.unpack(e + "h", h[70:72])[0]
        spacing, offset = struct.unpack(e + "3f", h[80:92]), int(struct.unpack(e + "f", h[108:112])[0])
        units = h[123]
        slope, zero = struct.unpack(e + "2f", h[112:120])
    if single and magic not in (b"n+1", b"n+2"):
        raise ValueError(f"{path.name} is not a single-file NIfTI volume")
    types = {2: "u1", 256: "i1", 512: "u2", 4: "i2", 768: "u4", 8: "i4", 16: "f4", 64: "f8"}
    if code not in types:
        raise ValueError(f"{path.name}: NIfTI data type {code} is not supported")
    if not 1 <= dim[0] <= 7:
        raise ValueError(f"{path.name}: bad number of dimensions {dim[0]}")
    size = [dim[k] if k <= dim[0] else 1 for k in range(1, 8)]
    if min(size) < 1 or max(size[5:]) > 1:
        raise ValueError(f"{path.name}: volume size {size} is not supported")
    unit = {1: "m", 2: "mm", 3: "um"}.get(units & 7, "unit") if magic[:1] == b"n" else "mm"
    dtype = np.dtype(e + types[code])
    # further volumes follow each other in the file: time first, then channels
    times, channels = size[3], size[4]
    c = want.pick("channel", [""] * channels, path.name) if channels > 1 else 0
    t = want.pick("time", [""] * times, path.name) if times > 1 else 0
    offset += (c * times + t) * math.prod(size[:3]) * dtype.itemsize
    packed = voxels.name.lower().endswith(".gz")
    v = open_data(voxels, 0, packed, dtype, size[:3], spacing, unit, path.name, inner=offset)
    if magic[:1] == b"n":
        v._place = _nifti_place(header)
        v._head = None if v._place is None else towards_head(v._place)
    # the file may keep value * slope + zero; Analyze has other fields in this place
    if (
        magic[:1] == b"n"
        and slope
        and math.isfinite(slope)
        and math.isfinite(zero)
        and (slope, zero) != (1, 0)
    ):
        out = np.empty(v.data.shape, np.float32)
        for k, plane in enumerate(v.data):
            out[k] = plane * np.float64(slope) + zero
        return Volume(out, v.spacing, v.unit, v.name, _place=v._place, _head=v._head)
    return v


def _stated(place):
    """A place in the body, or None for the plain one that programs write when they know no better."""
    plain = np.diag(np.abs(np.diag(place)))
    return place if np.isfinite(place).all() and not np.allclose(place, plain, atol=1e-6) else None


def _nifti_place(path):
    import nibabel

    try:
        h = nibabel.load(path).header
        for place, code in (h.get_sform(coded=True), h.get_qform(coded=True)):
            if code:
                return _stated(place)
    except Exception:  # noqa: BLE001, S110 - only a check of masks uses it, so a header that nibabel refuses still opens
        pass
    return None


def freesurfer(path, want) -> Volume:
    with open(path, "rb") as f:
        packed = f.read(2) == b"\x1f\x8b"
    with (gzip.open if packed else open)(path, "rb") as f:
        h = f.read(284)
    version, x, y, z, frames, code = struct.unpack(">6i", h[:24])
    types = {0: "u1", 1: ">i4", 3: ">f4", 4: ">i2", 10: ">u2"}
    if version != 1 or code not in types:
        raise ValueError(f"{path.name} is not a FreeSurfer volume")
    spacing = struct.unpack(">3f", h[30:42]) if struct.unpack(">h", h[28:30])[0] else (1, 1, 1)
    dtype = np.dtype(types[code])
    t = want.pick("time", [""] * frames, path.name) if frames > 1 else 0
    inner = 284 + t * x * y * z * dtype.itemsize
    v = open_data(path, 0, packed, dtype, (x, y, z), spacing, "mm", path.name, inner=inner)
    # three numbers for the direction of each axis, or the usual x to the left, y to the feet, z to the front
    v._head = struct.unpack(">9f", h[42:78])[2::3] if struct.unpack(">h", h[28:30])[0] else (0, -1, 0)
    return v


def nrrd(path, want) -> Volume:
    k: dict[str, str] = {}
    with open(path, "rb") as f:
        if not f.readline().startswith(b"NRRD"):
            raise ValueError(f"{path.name} is not an NRRD file")
        while line := f.readline().decode("utf-8", "replace").strip():
            if not line.startswith("#") and ": " in line and ":=" not in line:
                a, b = line.split(": ", 1)
                k[a.lower()] = b.strip()
        offset = f.tell()
    if k["dimension"] != "3":
        raise ValueError(f"{path.name} has {k['dimension']} dimensions, not 3")
    size = [int(s) for s in k["sizes"].split()]
    steps = k.get("space directions", "").replace("none", "").replace("(", " ").replace(")", "|").split("|")
    steps = [[float(s) for s in r.split(",")] for r in steps if r.strip()]
    spacing = None
    if "spacings" in k:
        spacing = [float(s) for s in k["spacings"].split()]
    elif steps:
        spacing = [math.hypot(*r) for r in steps]
    if spacing is not None and len(spacing) != 3:
        spacing = None
    space = k.get("space", "").lower()
    head = None
    known = space in ("ras", "las", "lps") or space.endswith("superior")
    if known and len(steps) == 3 and all(len(r) == 3 for r in steps):
        head = towards_head(np.transpose(steps))
    unit = "unit"
    if "space units" in k:
        unit = k["space units"].split('"')[1]
    elif len(space) == 3 or "anterior" in space or "posterior" in space:
        unit = "mm"
    names = {
        "u1": "uchar|unsigned char|uint8|uint8_t",
        "i1": "signed char|int8|int8_t",
        "u2": "ushort|unsigned short|unsigned short int|uint16|uint16_t",
        "i2": "short|short int|signed short|signed short int|int16|int16_t",
        "u4": "uint|unsigned int|uint32|uint32_t",
        "i4": "int|signed int|int32|int32_t",
        "f4": "float",
        "f8": "double",
    }
    code = next((c for c, n in names.items() if k["type"].lower() in n.split("|")), None)
    if code is None:
        raise ValueError(f"{path.name}: NRRD type {k['type']!r} is not supported")
    encoding = k["encoding"].lower()
    if encoding not in ("raw", "gz", "gzip"):
        raise ValueError(f"{path.name}: NRRD encoding {encoding!r} is not supported")
    data = k.get("data file") or k.get("datafile")
    if data and (data.startswith("LIST") or "%" in data):
        raise ValueError(f"{path.name}: a list of data files is not supported")
    if data and any(int(k.get(s, "0")) for s in ("byte skip", "byteskip", "line skip", "lineskip")):
        raise ValueError(f"{path.name}: skipped bytes or lines are not supported")
    dtype = np.dtype((">" if k.get("endian") == "big" else "<") + code)
    file, offset = (path.parent / data, 0) if data else (path, offset)
    v = open_data(file, offset, encoding != "raw", dtype, size, spacing, unit, path.name)
    v._head = head
    return v


def metaimage(path, want) -> Volume:
    k: dict[str, str] = {}
    with open(path, "rb") as f:
        while raw := f.readline(4096):
            line = raw.decode("utf-8", "replace")
            if "=" not in line:
                break
            a, b = (s.strip() for s in line.split("=", 1))
            k[a] = b
            if a == "ElementDataFile":
                break
        offset = f.tell()
    if "ElementDataFile" not in k or "NDims" not in k:
        raise ValueError(f"{path.name} is not a MetaImage file")
    if k["NDims"] != "3":
        raise ValueError(f"{path.name} has {k['NDims']} dimensions, not 3")
    if k.get("ElementNumberOfChannels", "1") != "1":
        raise ValueError(f"{path.name} has several channels")
    size = [int(s) for s in k["DimSize"].split()]
    spacing = k.get("ElementSpacing") or k.get("ElementSize")
    spacing = [float(s) for s in spacing.split()] if spacing else None
    types = dict(
        MET_UCHAR="u1",
        MET_CHAR="i1",
        MET_USHORT="u2",
        MET_SHORT="i2",
        MET_UINT="u4",
        MET_INT="i4",
        MET_FLOAT="f4",
        MET_DOUBLE="f8",
    )
    if k["ElementType"] not in types:
        raise ValueError(f"{path.name}: MetaImage type {k['ElementType']} is not supported")

    def yes(*names):
        return any(k.get(n, "").lower() in ("true", "1") for n in names)

    dtype = np.dtype(
        (">" if yes("BinaryDataByteOrderMSB", "ElementByteOrderMSB") else "<") + types[k["ElementType"]]
    )
    data = k["ElementDataFile"]
    if data.startswith("LIST") or "%" in data:
        raise ValueError(f"{path.name}: a list of data files is not supported")
    file = path
    if data != "LOCAL":
        file, offset = path.parent / data, max(0, int(k.get("HeaderSize", "0")))
        if not file.is_file():
            raise FileNotFoundError(f"{path.name} points to {data}, which is missing")
        if k.get("HeaderSize") == "-1":
            offset = file.stat().st_size - math.prod(size) * dtype.itemsize
    v = open_data(file, offset, yes("CompressedData"), dtype, size, spacing, "mm", path.name)
    v._place = _meta_place(k, spacing)
    v._head = None if v._place is None else towards_head(v._place)
    return v


def _meta_place(k, spacing):
    try:
        numbers = lambda *names: [float(v) for v in next(k[n] for n in names if n in k).split()]
        place = np.eye(4)
        place[:3, 3] = numbers("Offset", "Position", "Origin")
        if any(n in k for n in ("TransformMatrix", "Orientation", "Rotation")):
            # one row for the direction of each axis
            place[:3, :3] = np.reshape(numbers("TransformMatrix", "Orientation", "Rotation"), (3, 3)).T
        place[:3, :3] *= spacing or (1, 1, 1)
    except (StopIteration, ValueError):
        return None
    # MetaImage counts x and y towards the left and back of the body, and NIfTI towards the right and front
    place = _stated(place)
    return None if place is None else np.diag([-1.0, -1, 1, 1]) @ place


def scanco(path, want) -> Volume:
    """Scanco .isq: a header of 512-byte blocks, then 16-bit voxels."""
    with open(path, "rb") as f:
        h = f.read(512)
    if h[:16] != b"CTDATA-HEADER_V1" or len(h) < 512:
        raise ValueError(f"{path.name} is not a Scanco ISQ file")
    n = struct.unpack("<128i", h)
    size = n[11:14]
    spacing = [um / max(1, count) for um, count in zip(n[14:17], size, strict=True)]
    return open_data(
        path, 0, False, np.dtype("<i2"), size, spacing, "um", path.name, inner=(n[127] + 1) * 512
    )


def _amira_runs(raw: bytes, count: int) -> bytes:
    """Undo HxByteRLE: a count, then one byte to repeat, or as many bytes as they are if the top bit is set."""
    out, i, have = [], 0, 0
    while have < count:
        n = raw[i]
        if n & 128:
            n &= 127
            out.append(raw[i + 1 : i + 1 + n])
            i += 1 + n
        else:
            out.append(raw[i + 1 : i + 2] * n)
            i += 2
        if n == 0:
            raise ValueError("bad run length")
        have += n
    return b"".join(out)


def amira(path, want) -> Volume:
    with open(path, "rb") as f:
        head = b""
        while b"\n@1" not in head and len(head) < 1 << 24 and (more := f.read(1 << 16)):
            head += more
    text = head.split(b"\n@1")[0].decode("latin-1")
    first = text.split("\n", 1)[0]
    if not re.match(r"#\s*(AmiraMesh|Avizo)", first):
        raise ValueError(f"{path.name} is not an Amira file")
    lattice = re.search(r"define\s+Lattice\s+(\d+)\s+(\d+)\s+(\d+)", text)
    if not lattice:
        raise ValueError(f"{path.name} holds a surface or a graph, not a volume")
    size = [int(n) for n in lattice.groups()]
    kind = re.search(r'CoordType\s+"(\w+)"', text)
    if kind and kind[1] != "uniform":
        raise ValueError(f"{path.name} has {kind[1]} coordinates; only uniform ones are supported")
    codes = dict(byte="u1", short="i2", ushort="u2", int="i4", float="f4", double="f8")
    fields = re.findall(
        r"^\s*Lattice\s*\{\s*(\w+)\s+(\w+)\s*\}\s*(?:=\s*)?@(\d+)(?:\((\w+),\s*(\d+)\))?", text, re.M
    )
    fields = [f for f in fields if f[0] in codes]
    if not fields:
        raise ValueError(f"{path.name} holds no volume with one value per voxel")
    code, _, number, packing, packed_size = fields[
        want.pick("image", [f[1] for f in fields], path.name) if len(fields) > 1 else 0
    ]
    spacing = None
    if box := re.search(r"BoundingBox\s+([^,\n]+)", text):
        b = [float(v) for v in box[1].split()]  # from the middle of the first voxel to that of the last
        spacing = [abs(b[2 * k + 1] - b[2 * k]) / max(1, size[k] - 1) for k in range(3)]
    unit = re.search(r'Coordinates\s+"([^"]+)"', text)
    unit = unit[1] if unit else "unit"
    big = "BINARY" in first and "LITTLE" not in first
    dtype = np.dtype((">" if big else "<") + codes[code])
    count = math.prod(size)
    marker = f"\n@{number}\n".encode()
    with open(path, "rb") as f:  # find where the voxels start
        at, back = 0, b""
        while True:
            chunk = f.read(1 << 24)
            if not chunk:
                raise ValueError(f"{path.name} ends before its voxels")
            block = back + chunk
            if (k := block.find(marker, 0)) >= 0:
                start = at - len(back) + k + len(marker)
                break
            at += len(chunk)
            back = block[-len(marker) :]
        if "ASCII" in first:
            f.seek(start)
            words = f.read().split(b"\n@")[0].split()[:count]
            data = np.array(words, dtype="f8").astype(dtype)
        elif not packing:
            return open_data(path, 0, False, dtype, size, spacing, unit, path.name, inner=start)
        elif packing == "HxZip":
            return open_data(path, start, True, dtype, size, spacing, unit, path.name)
        elif packing == "HxByteRLE":
            f.seek(start)
            data = np.frombuffer(_amira_runs(f.read(int(packed_size)), count * dtype.itemsize), dtype)
        else:
            raise ValueError(f"{path.name}: Amira packing {packing} is not supported")
    return build(path.name, data[:count].reshape(size[::-1]), "zyx", want, spacing, unit)


_VTK = dict(
    Int8="i1", UInt8="u1", Int16="i2", UInt16="u2", Int32="i4", UInt32="u4", Float32="f4", Float64="f8",
    Int64="i8", UInt64="u8",
)  # fmt: skip


def _vtk_blocks(raw: bytes, count: np.dtype, packing: str) -> bytes:
    """One array of a VTK XML file: a size and the bytes, or a table of sizes and packed blocks."""
    step = count.itemsize
    if not packing:
        n = int(np.frombuffer(raw, count, 1)[0])
        return raw[step : step + n]
    if "ZLib" in packing:
        unpack = zlib.decompress
    elif "LZMA" in packing:
        from lzma import decompress as unpack
    else:
        raise ValueError(f"VTK packing {packing} is not supported; save the file with ZLib or none")
    blocks = int(np.frombuffer(raw, count, 1)[0])
    sizes = np.frombuffer(raw, count, blocks, 3 * step)
    at, out = (3 + blocks) * step, []
    for n in sizes:
        out.append(unpack(raw[at : at + int(n)]))
        at += int(n)
    return b"".join(out)


def _vtk_text(text: str, count: np.dtype, packing: str) -> bytes:
    """The same, as base64 text. The table of sizes is encoded on its own."""
    text = "".join(text.split())
    if not packing:
        return _vtk_blocks(base64.b64decode(text), count, "")
    first = base64.b64decode(text[: 4 * math.ceil(count.itemsize / 3)])
    table = (3 + int(np.frombuffer(first, count, 1)[0])) * count.itemsize
    cut = 4 * math.ceil(table / 3)
    return _vtk_blocks(base64.b64decode(text[:cut]) + base64.b64decode(text[cut:]), count, packing)


def _points_or_cells(name, count, points):
    """Voxels can sit on the points or fill the cells between them."""
    if count == math.prod(points):
        return points
    cells = [max(1, n - 1) for n in points]
    if count == math.prod(cells):
        return cells
    raise ValueError(f"{name} has {count} values, which does not fit its size {points}")


def vtk_xml(path, want) -> Volume:
    raw = path.read_bytes()
    tail = b""
    if (k := raw.find(b"<AppendedData")) >= 0:
        start = raw.index(b"_", raw.index(b">", k)) + 1
        encoded = b"base64" in raw[k:start]
        tail, raw = raw[start:], raw[:k] + b"</VTKFile>"
        if encoded:
            tail = tail[: tail.index(b"<")]
    root = ET.fromstring(raw)
    if root.get("type") != "ImageData":
        raise ValueError(f"{path.name} holds {root.get('type')}, not a volume")
    image = root.find("ImageData")
    pieces = image.findall("Piece")
    if len(pieces) != 1:
        raise ValueError(f"{path.name} is split into {len(pieces)} pieces, which is not supported")
    e = [int(v) for v in (pieces[0].get("Extent") or image.get("WholeExtent")).split()]
    points = [e[2 * k + 1] - e[2 * k] + 1 for k in range(3)]
    spacing = [float(v) for v in image.get("Spacing", "1 1 1").split()]
    arrays = [a for part in ("PointData", "CellData") for a in pieces[0].findall(f"{part}/DataArray")]
    arrays = [a for a in arrays if a.get("NumberOfComponents", "1") == "1" and a.get("type") in _VTK]
    if not arrays:
        raise ValueError(f"{path.name} holds no volume with one value per voxel")
    names = [a.get("Name", "") for a in arrays]
    a = arrays[want.pick("image", names, path.name) if len(arrays) > 1 else 0]
    order = ">" if root.get("byte_order") == "BigEndian" else "<"
    dtype, count = (
        np.dtype(order + _VTK[a.get("type")]),
        np.dtype(order + _VTK[root.get("header_type", "UInt32")]),
    )
    packing = root.get("compressor", "")
    if a.get("format") == "ascii":
        data = np.array(a.text.split(), dtype="f8").astype(dtype)
    else:
        if a.get("format") == "appended":
            part = tail[int(a.get("offset", "0")) :]
            voxels = (
                _vtk_text(part.decode("ascii"), count, packing)
                if encoded
                else _vtk_blocks(part, count, packing)
            )
        else:
            voxels = _vtk_text(a.text, count, packing)
        data = np.frombuffer(voxels, dtype)
    size = _points_or_cells(path.name, data.size, points)
    return build(path.name, data.reshape(size[::-1]), "zyx", want, spacing)


def vtk_legacy(path, want) -> Volume:
    raw = path.read_bytes()
    lines = raw[:4096].split(b"\n")
    if not lines[0].startswith(b"# vtk DataFile"):
        raise ValueError(f"{path.name} is not a VTK file")
    text = raw[:65536].decode("latin-1")
    if not re.search(r"^DATASET\s+STRUCTURED_POINTS", text, re.M | re.I):
        raise ValueError(f"{path.name} does not hold a volume (STRUCTURED_POINTS)")
    points = [int(v) for v in re.search(r"^DIMENSIONS\s+(.+)$", text, re.M | re.I)[1].split()]
    space = re.search(r"^(?:SPACING|ASPECT_RATIO)\s+(.+)$", text, re.M | re.I)
    count = int(re.search(r"^(?:POINT|CELL)_DATA\s+(\d+)", text, re.M | re.I)[1])
    names = dict(
        unsigned_char="u1", char="i1", unsigned_short="u2", short="i2", unsigned_int="u4", int="i4",
        float="f4", double="f8", vtktypeint64="i8", vtktypeuint64="u8",
    )  # fmt: skip
    a = re.search(
        r"^SCALARS\s+\S+\s+(\w+)(?:[ \t]+(\d+))?[ \t]*\r?\nLOOKUP_TABLE\s+\S+[ \t]*\r?\n", text, re.M | re.I
    )
    if a is None:
        a = re.search(r"^FIELD\s+\S+\s+\d+[ \t]*\r?\n\S+\s+()1\s+\d+\s+(\w+)[ \t]*\r?\n", text, re.M | re.I)
        kind, parts = (a[2], "1") if a else ("", "1")
    else:
        kind, parts = a[1], a[2] or "1"
    if a is None or kind.lower() not in names or parts != "1":
        raise ValueError(f"{path.name} holds no volume with one value per voxel")
    dtype = np.dtype(">" + names[kind.lower()])
    size = _points_or_cells(path.name, count, points)
    spacing = [float(v) for v in space[1].split()] if space else None
    if lines[2].strip().upper() == b"BINARY":
        return open_data(path, 0, False, dtype, size, spacing, "", path.name, inner=a.end())
    data = np.array(raw[a.end() :].split()[:count], dtype="f8").astype(dtype.newbyteorder("="))
    return build(path.name, data.reshape(size[::-1]), "zyx", want, spacing)
