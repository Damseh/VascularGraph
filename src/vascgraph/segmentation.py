"""From a raw volume to a vessel map, with published deep learning models.

This step is separate from the VascGraph method: :func:`extract` takes any vessel map. It needs PyTorch
(``pip install "vascgraph[segment]"``). The weights are downloaded on first use and kept in a cache folder.
"""

from __future__ import annotations

import gzip
import hashlib
import math
import os
import struct
import sys
import tempfile
import urllib.request
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from .io import Volume, check_spacing, read_volume
from .masking import box, read_mask


@dataclass(frozen=True)
class Model:
    """A published segmentation model."""

    title: str
    url: str
    sha256: str
    megabytes: int
    patch: int  #: side of the blocks the model was trained on, in voxels
    clip: tuple[float, float]  #: percentiles of the brightness that become 0 and 1
    licence: str
    citation: str


MODELS = {
    "vesselfm": Model(
        "vesselFM",
        "https://huggingface.co/bwittmann/vesselFM/resolve/60fe0454ab8718e766e96390e13f1a199b5f6148/vesselFM_all.pt",
        "8a6f1e0939e76cd0737c344d2ad3f56767c67cafa8bd3a5faef129d4879733c6",
        126,
        128,
        (1, 99.9),
        "research and non-commercial use only, which also covers the segmentations it makes; "
        "https://huggingface.co/bwittmann/vesselFM/blob/main/LICENSE",
        "Wittmann et al., vesselFM: A Foundation Model for Universal 3D Blood Vessel Segmentation, CVPR 2025",
    ),
    "vesselsim": Model(
        "VesselSim",
        "https://huggingface.co/e-rain/VesselSim/resolve/190a52644193433b5ace2d7a87ca5e9792227f0b/vesselsim.ckpt",
        "deadfe9c1b9c39efc5335372f79dc0d8c3701c36d935219ca7b498d2faf557b3",
        522,
        96,
        (1, 99),
        "CC BY 4.0; https://huggingface.co/e-rain/VesselSim",
        "Rainville et al., VesselSim: learning 3D blood vessel segmentation without expert annotations, MICCAI 2026",
    ),
}


def _torch():
    try:
        import torch
    except ImportError as e:
        import platform

        if sys.platform == "darwin" and platform.machine() == "x86_64":
            raise ImportError(
                "segmentation needs PyTorch, which has no current version for Macs with an Intel processor. "
                "Use the Docker version of VascGraph, or open an image that is already segmented"
            ) from e
        raise ImportError('segmentation needs PyTorch 2.6 or newer: pip install "torch>=2.6"') from e
    return torch


def cache_folder() -> Path:
    """Where the weights are kept. Set VASCGRAPH_CACHE to choose another folder."""
    if own := os.environ.get("VASCGRAPH_CACHE"):
        return Path(own)
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", Path.home())) / "vascgraph"
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "vascgraph"


def download_weights(model: str = "vesselfm", progress=None) -> Path:
    """Download the weights of a model, unless they are in the cache, and return their path."""
    m = _model(model)
    path = cache_folder() / f"{model}-{m.sha256[:12]}{Path(m.url).suffix}"
    if path.is_file():
        return path
    warnings.warn(f"downloading {m.title} ({m.megabytes} MB) to {path}. Licence: {m.licence}", stacklevel=3)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, part = tempfile.mkstemp(dir=path.parent, suffix=".part")
    try:
        digest, done = hashlib.sha256(), 0
        with os.fdopen(fd, "wb") as f, urllib.request.urlopen(m.url, timeout=60) as r:
            total = int(r.headers.get("Content-Length") or m.megabytes * 10**6)
            while chunk := r.read(1 << 20):
                f.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if progress:
                    progress("download", done, total)
        if digest.hexdigest() != m.sha256:
            raise OSError(f"the downloaded weights of {m.title} are damaged or were changed; try again")
        os.replace(part, path)
    finally:
        if os.path.exists(part):
            os.unlink(part)
    return path


def _model(name) -> Model:
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}. Available: {', '.join(MODELS)}")
    return MODELS[name]


def _network():
    """The 3D U-Net that both models use (MONAI's DynUNet with these settings, with the same weight names)."""
    torch = _torch()
    nn = torch.nn

    class Conv(nn.Module):
        def __init__(self, a, b, k, stride=1, bias=False, up=False):
            super().__init__()
            kind = nn.ConvTranspose3d if up else nn.Conv3d
            self.conv = kind(a, b, k, stride, 0 if up else k // 2, bias=bias)

        def forward(self, x):
            return self.conv(x)

    class Block(nn.Module):
        def __init__(self, a, b, stride=1, residual=True):
            super().__init__()
            self.conv1, self.norm1 = Conv(a, b, 3, stride), nn.InstanceNorm3d(b, affine=True)
            self.conv2, self.norm2 = Conv(b, b, 3), nn.InstanceNorm3d(b, affine=True)
            self.act = nn.LeakyReLU(0.01, inplace=True)
            if residual:
                self.conv3, self.norm3 = Conv(a, b, 1, stride), nn.InstanceNorm3d(b, affine=True)
            self.residual = residual

        def forward(self, x):
            y = self.norm2(self.conv2(self.act(self.norm1(self.conv1(x)))))
            return self.act(y + self.norm3(self.conv3(x)) if self.residual else y)

    class Up(nn.Module):
        def __init__(self, a, b):
            super().__init__()
            self.transp_conv, self.conv_block = Conv(a, b, 2, 2, up=True), Block(2 * b, b, residual=False)

        def forward(self, x, skip):
            return self.conv_block(torch.cat((self.transp_conv(x), skip), 1))

    class Out(nn.Module):
        def __init__(self, a):
            super().__init__()
            self.conv = Conv(a, 1, 1, bias=True)

        def forward(self, x):
            return self.conv(x)

    class Net(nn.Module):
        def __init__(self, f=(32, 64, 128, 256, 320, 320)):
            super().__init__()
            self.input_block = Block(1, f[0])
            self.downsamples = nn.ModuleList(Block(a, b, 2) for a, b in pairwise(f[:-1]))
            self.bottleneck = Block(f[-2], f[-1], 2)
            self.upsamples = nn.ModuleList(Up(a, b) for a, b in zip(f[:0:-1], f[-2::-1]))
            self.output_block = Out(f[0])

        def forward(self, x):
            skips = [self.input_block(x)]
            for down in self.downsamples:
                skips.append(down(skips[-1]))
            x = self.bottleneck(skips[-1])
            for up in self.upsamples:
                x = up(x, skips.pop())
            return self.output_block(x)

    return Net()


# Training settings that the VesselSim file holds besides its weights. They are not used here, so placeholders
# stand in for them: PyTorch then reads the file in its safe mode, which runs no code from it.
_PLACEHOLDERS = (
    "omegaconf.nodes.AnyNode",
    "omegaconf.base.ContainerMetadata",
    "omegaconf.base.Metadata",
    "omegaconf.listconfig.ListConfig",
    "monai.utils.enums.SpaceKeys",
    "monai.utils.enums.MetaKeys",
    "monai.utils.enums.TraceKeys",
    "monai.data.meta_tensor.MetaTensor",
    "typing.Any",
    "collections.defaultdict",
    "builtins.list",
    "builtins.dict",
    "builtins.int",
)


def _load(path):
    torch = _torch()
    import collections

    real = {"collections.defaultdict": collections.defaultdict, "builtins.list": list, "builtins.dict": dict}
    real["builtins.int"] = int
    real["monai.data.meta_tensor.MetaTensor"] = type("MetaTensor", (torch.Tensor,), {})

    def placeholder(name):
        def new(cls, *a, **k):
            return object.__new__(cls)

        return type(name.rsplit(".", 1)[1], (), {"__new__": new, "__init__": lambda self, *a, **k: None,
                                                 "__hash__": object.__hash__})  # fmt: skip

    safe = [(real.get(n) or placeholder(n), n) for n in _PLACEHOLDERS]
    with torch.serialization.safe_globals(safe):
        state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    state = {k.removeprefix("model.").removeprefix("seg."): v for k, v in state.items()}
    net = _network()
    # skip_layers repeats weights under a second name; recon is a training-only part of VesselSim
    net.load_state_dict({k: v for k, v in state.items() if not k.startswith(("skip_layers.", "recon."))})
    return net.eval().requires_grad_(False)


class _Grid:
    """Reads a volume on a cubic grid, a few slices at a time, scaled so that vessels are bright and in 0..1."""

    def __init__(self, data, size, step, low, high):
        self.data, self.low, self.high = data, low, high
        self.shape = tuple(
            max(1, math.floor((n - 1) * s / step + 1e-6) + 1) for n, s in zip(data.shape, size)
        )
        self.axes = []
        for n, s, m in zip(data.shape, size, self.shape):
            at = np.minimum(np.arange(m) * step / s, n - 1)
            i = np.minimum(at.astype(np.int64), max(n - 2, 0))
            self.axes.append((i, np.minimum(i + 1, n - 1), (at - i).astype(np.float32)))

    @staticmethod
    def _blend(a, axis, i, j, w):
        if not w.any():
            return a.take(i, axis)
        w = w.reshape([-1 if k == axis else 1 for k in range(3)])
        return a.take(i, axis) * (1 - w) + a.take(j, axis) * w

    def slices(self, start, stop):
        i, j, w = (v[start:stop] for v in self.axes[0])
        first = int(i[0])
        a = np.asarray(self.data[first : int(j[-1]) + 1]).astype(np.float32)
        a = np.nan_to_num((a - self.low) / (self.high - self.low), nan=0.0).clip(0, 1)
        a = self._blend(a, 0, i - first, j - first, w)
        for axis in (1, 2):
            a = self._blend(a, axis, *self.axes[axis])
        return a


def _starts(n, patch, step):
    """Block positions along an axis. A short axis gets one block, centred on it."""
    if n <= patch:
        return [-((patch - n) // 2)]
    k = math.ceil((n - patch) / step)
    return [min(i * step, n - patch) for i in range(k + 1)]


def _fill(a, here, patch):
    """Fill a block around a volume that is thinner: mirrored, or with zeros when under half a block is there."""
    for axis, h in enumerate(here):
        edges = [(0, 0)] * 3
        edges[axis] = (h.start, patch - h.stop)
        a = np.pad(a, edges, "reflect" if a.shape[axis] > patch / 2 else "constant")
    return a


def _plan(shape, patch, step, inside=None):
    """The blocks as [(z, [(y, x), ...]), ...]. With a mask, blocks that lie outside it are left out."""
    zs, ys, xs = (_starts(n, patch, step) for n in shape)
    at = lambda s: slice(max(s, 0), s + patch)
    return [
        (z, [(y, x) for y in ys for x in xs if inside is None or inside[at(z), at(y), at(x)].any()])
        for z in zs
    ]


def _predict(net, grid, patch, step, plan, device, tick):
    """Vessel probability (0..255) on the grid. Only as many slices as a block is deep are held as numbers."""
    torch = _torch()
    Z, Y, X = grid.shape
    out = np.empty(grid.shape, np.uint8)
    span = lambda s, n: (max(s, 0), min(s + patch, n))
    total = np.zeros((patch, Y, X), np.float32)
    count = np.zeros((patch, Y, X), np.float32)
    # blocks fade into each other across their overlap, so that no seams show
    ramp = np.minimum(np.arange(1, patch + 1), np.arange(patch, 0, -1)) / max(1, patch - step + 1)
    ramp = ramp.clip(0, 1).astype(np.float32)
    weight = ramp[:, None, None] * ramp[:, None] * ramp
    for k, (z, blocks) in enumerate(plan):
        z0, z1 = span(z, Z)
        layer = grid.slices(z0, z1) if blocks else None
        for y, x in blocks:
            (y0, y1), (x0, x1) = span(y, Y), span(x, X)
            here = np.s_[z0 - z : z1 - z, y0 - y : y1 - y, x0 - x : x1 - x]
            block = _fill(layer[:, y0:y1, x0:x1], here, patch)
            with torch.inference_mode():
                p = net(torch.from_numpy(block)[None, None].to(device))[0, 0].float().cpu().numpy()
            total[: z1 - z0, y0:y1, x0:x1] += p[here] * weight[here]
            count[: z1 - z0, y0:y1, x0:x1] += weight[here]
            tick()
        ready = (plan[k + 1][0] if k + 1 < len(plan) else z1) - z0  # slices that no later block touches
        logit = np.full((ready, Y, X), -30, np.float32)  # no vessel where no block was needed
        np.divide(total[:ready], count[:ready], out=logit, where=count[:ready] > 0)
        out[z0 : z0 + ready] = np.rint(255 / (1 + np.exp(-logit.clip(-30, 30)))).astype(np.uint8)
        for a in (total, count):
            a[: patch - ready] = a[ready:].copy()
            a[patch - ready :] = 0
    return out


def _range(data, vessels, clip, inside=None):
    """Brightness limits, from percentiles of up to a few million voxels. With a mask, only those inside it count."""
    if inside is not None:
        part = box(inside)
        data, inside = data[part], inside[part]
    skip = max(1, math.ceil((data.size / 4e6) ** (1 / 3)))
    s = np.asarray(data[::skip, ::skip, ::skip])
    if inside is not None:
        chosen = inside[::skip, ::skip, ::skip]
        s = s[chosen] if chosen.any() else np.asarray(data)[inside]
    s = s.astype(np.float32)
    s = s[np.isfinite(s)]
    if not s.size or s.min() == s.max():
        raise ValueError(
            f"the volume has the same value everywhere{' inside the mask' if inside is not None else ''}"
        )
    if len(np.unique(s[:: max(1, s.size // 100000)])) <= 2 and len(np.unique(s)) <= 2:
        warnings.warn(
            "this volume holds two values only, so it looks segmented already; extract() can use it as it is",
            stacklevel=3,
        )
    low, high = (
        float(v) for v in np.percentile(s, clip if vessels == "bright" else [100 - c for c in clip[::-1]])
    )
    if low == high:
        low, high = float(s.min()), float(s.max())
    return (low, high) if vessels == "bright" else (high, low)


def segment(
    volume,
    *,
    mask=None,
    mask_grow: float = 0,
    model: str = "vesselfm",
    spacing=None,
    unit: str | None = None,
    vessels: str = "bright",
    threshold: float = 0.5,
    scales=(1.0,),
    grid: float | None = None,
    clip=None,
    overlap: float = 0.25,
    min_size: int = 200,
    device: str | None = None,
    weights=None,
    progress: Callable[[str, int, int], None] | None = None,
) -> Volume:
    """Find the vessels in a raw volume. The result goes straight into :func:`extract`.

    Parameters
    ----------
    volume, spacing, unit
        As in :func:`extract`, but with image brightness instead of a vessel map.
    mask, mask_grow
        Keep only the vessels inside this mask, for example a brain mask that leaves out skull and scalp. It has the
        same voxels as the volume, and values above 0 are inside. ``mask_grow`` moves its border outwards by a
        distance in the unit of the spacing. The brightness limits come from the inside only, and blocks outside
        are skipped. See :func:`read_mask`.
    model
        ``"vesselfm"`` or ``"vesselsim"``. See ``vascgraph.MODELS`` for their licences.
    vessels
        ``"bright"`` or ``"dark"``: whether vessels are brighter or darker than their surroundings.
    threshold
        Vessel probability, between 0 and 1, above which a voxel counts as vessel. Lower finds more vessels.
    scales
        Resolutions to run at and average. ``(1, 0.5)`` helps when vessels are many voxels wide.
    grid
        Side of the cubic voxels that the model sees, in the unit of the spacing. Default: the finest spacing.
    clip
        Percentiles of the brightness that become 0 and 1. Default: (1, 99.9) for vesselFM, which did better than
        its authors' (1, 99) when vessels fill little of the volume, and (1, 99) for VesselSim.
    overlap
        Overlap of neighbouring blocks, from 0 to below 1. More is slower and a little smoother.
    min_size
        Separate pieces with fewer voxels than this are removed. 0 keeps everything.
    device
        ``"cuda"``, ``"mps"`` or ``"cpu"``. Default: a graphics card when PyTorch finds one.
    weights
        Path to a weights file that you downloaded yourself.
    """
    m = _model(model)
    if vessels not in ("bright", "dark"):
        raise ValueError('vessels must be "bright" or "dark"')
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1")
    clip = tuple(float(c) for c in (m.clip if clip is None else clip))
    if len(clip) != 2 or not 0 <= clip[0] < clip[1] <= 100:
        raise ValueError("clip must be two percentiles, such as (1, 99)")
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be at least 0 and below 1")
    scales = tuple(float(s) for s in scales)
    if not scales or not all(0 < s <= 4 for s in scales):
        raise ValueError("scales must be above 0 and at most 4")
    if isinstance(volume, (str, os.PathLike)):
        volume = read_volume(volume)
    elif not isinstance(volume, Volume):
        volume = Volume(np.asarray(volume))
    if volume.data.dtype.kind not in "buif":
        raise TypeError(f"voxels of type {volume.data.dtype} are not supported")
    given = check_spacing(spacing) if spacing is not None else volume.spacing
    if given is None and volume.name != "array":
        warnings.warn(
            f"{volume.name} gives no voxel spacing, so cubic voxels of side 1 are assumed. Pass spacing=(x, y, z) to set it.",
            stacklevel=2,
        )
    unit = unit or (volume.unit if volume.spacing else "unit")
    size = (given or (1.0, 1.0, 1.0))[::-1]
    if grid is not None and not (math.isfinite(grid) and grid > 0):
        raise ValueError(f"grid must be positive; got {grid}")
    side = float(grid or min(size))
    inside = None if mask is None else read_mask(mask, volume, grow=mask_grow, spacing=given)
    limits = _range(volume.data, vessels, clip, inside)

    torch = _torch()
    if device is None:
        mps = getattr(torch.backends, "mps", None)
        device = "cuda" if torch.cuda.is_available() else "mps" if mps and mps.is_available() else "cpu"
    net = _load(weights or download_weights(model, progress)).to(device)

    grids = [_Grid(volume.data, size, side / s, *limits) for s in scales]
    step = max(1, round(m.patch * (1 - overlap)))
    kept = [None if inside is None else _on_grid(inside, size, side / s) for s in scales]
    plans = [_plan(g.shape, m.patch, step, k) for g, k in zip(grids, kept)]
    blocks = sum(len(row) for plan in plans for _, row in plan)
    done = 0

    def tick():
        nonlocal done
        done += 1
        if progress:
            progress("segment", done, blocks)

    maps = [_predict(net, g, m.patch, step, plan, device, tick) for g, plan in zip(grids, plans)]
    shape = _Grid(volume.data, size, side, *limits).shape
    limit = threshold * 255
    if scales == (1.0,):
        found = maps[0] > limit
    else:
        found = np.empty(shape, bool)
        views = [_Grid(p, (side / s,) * 3, side, 0, 1) for p, s in zip(maps, scales)]
        for z in range(0, shape[0], 32):
            top = min(z + 32, shape[0])
            found[z:top] = sum(_resized(v, p, z, top, shape) for v, p in zip(views, maps)) / len(maps) > limit
    if inside is not None:
        found &= kept[0] if scales == (1.0,) else _on_grid(inside, size, side)
    if min_size > 1:
        from scipy import ndimage

        label, n = ndimage.label(found, np.ones((3, 3, 3)))
        keep = np.bincount(label.ravel(), minlength=n + 1) >= min_size
        keep[0] = False
        found = keep[label]
    if not found.any():
        warnings.warn("no vessels were found. Try a lower threshold, or vessels='dark'.", stacklevel=2)
    return Volume(
        found.astype(np.uint8),
        (side,) * 3 if given else None,
        unit,
        f"{volume.name}, segmented with {m.title}{'' if inside is None else ' inside a mask'}",
    )


def _on_grid(inside, size, side):
    """A mask on the working grid."""
    grid = _Grid(inside, size, side, 0, 1)
    out = np.empty(grid.shape, bool)
    for z in range(0, len(out), 32):
        out[z : z + 32] = grid.slices(z, z + 32) >= 0.5
    return out


def _resized(view, data, start, stop, shape):
    """Slices of a map at another resolution, on the working grid of the given shape."""
    axes = []
    for (i, j, w), n, m in zip(view.axes, data.shape, shape):
        pad = m - len(i)  # the coarser grid can end just before the last voxels
        last = np.full(max(pad, 0), n - 1)
        axes.append((np.r_[i, last][:m], np.r_[j, last][:m], np.r_[w, np.zeros(len(last), np.float32)][:m]))
    i, j, w = (v[start:stop] for v in axes[0])
    a = _Grid._blend(data[i[0] : j[-1] + 1].astype(np.float32), 0, i - i[0], j - i[0], w)
    for axis in (1, 2):
        a = _Grid._blend(a, axis, *axes[axis])
    return a


def save_volume(volume: Volume, path) -> Path:
    """Write a volume, such as a segmentation, as ``.nii`` or ``.nii.gz``, to check it in an image viewer."""
    path = Path(path)
    name = path.name.lower()
    if not name.endswith((".nii", ".nii.gz")):
        raise ValueError("the file name must end in .nii or .nii.gz")
    codes = {"u1": 2, "i1": 256, "u2": 512, "i2": 4, "u4": 768, "i4": 8, "f4": 16, "f8": 64}
    data = volume.data.astype("u1") if volume.data.dtype.kind == "b" else volume.data
    kind = f"{data.dtype.kind}{data.dtype.itemsize}"
    if kind not in codes:
        raise TypeError(f"voxels of type {data.dtype} cannot be saved")
    if max(data.shape) > 32767:
        raise ValueError("a NIfTI-1 file holds at most 32767 voxels along an axis")
    sx, sy, sz = volume.spacing or (1.0, 1.0, 1.0)
    h = bytearray(352)
    struct.pack_into("<i", h, 0, 348)
    struct.pack_into("<8h", h, 40, 3, *data.shape[::-1], 1, 1, 1, 1)
    struct.pack_into("<2h", h, 70, codes[kind], 8 * data.dtype.itemsize)
    struct.pack_into("<8f", h, 76, 1, sx, sy, sz, 1, 1, 1, 1)
    struct.pack_into("<3f", h, 108, 352, 1, 0)
    h[123] = {"m": 1, "mm": 2, "um": 3}.get(volume.unit, 0)
    struct.pack_into("<2h", h, 252, 0, 1)
    for row, r in enumerate(((sx, 0, 0, 0), (0, sy, 0, 0), (0, 0, sz, 0))):
        struct.pack_into("<4f", h, 280 + 16 * row, *r)
    h[344:348] = b"n+1\0"
    with gzip.open(path, "wb", 4) if name.endswith(".gz") else open(path, "wb") as f:
        f.write(h)
        for z in data:
            f.write(np.ascontiguousarray(z, data.dtype.newbyteorder("<")).tobytes())
    return path
