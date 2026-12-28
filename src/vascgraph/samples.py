"""Small real scans for trying VascGraph.

>>> import vascgraph
>>> scan = vascgraph.sample("two-photon")

The small ones are part of the package. ``data/SOURCES.md`` beside this file gives the source, the licence and the
changes of each. None of them is a result of a segmentation model.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.resources import as_file, files
from pathlib import Path

import numpy as np

from .io import Volume, read_volume
from .segmentation import cache_folder


@dataclass(frozen=True)
class Sample:
    """A scan that comes with VascGraph or is downloaded on first use."""

    title: str
    raw: bool  #: True for an image, which must be segmented first; False for a vessel map
    source: str
    licence: str
    extract_options: dict = field(default_factory=dict)  #: settings of :func:`extract` that suit it
    segment_options: dict = field(default_factory=dict)  #: settings of :func:`segment` that suit it
    model: str = "vesselfm"  #: the model that ``vascgraph demo`` uses for a raw one
    url: str = ""  #: where it is downloaded from; empty when it comes with the package
    sha256: str = ""
    megabytes: int = 0
    ending: str = ".nii.gz"
    brain: tuple[
        int, ...
    ] = ()  #: centre and half axes, in voxels as z, y, x, of a rough outline of the brain


_TEIKARI = "vesselNN_dataset, Teikari et al. 2016, https://github.com/petteriTeikari/vesselNN_dataset"
_WIDE = {"margin": 24}  # the widest vessel is about 18 voxels in radius
_BOTH = {"scales": (1, 0.5)}  # at full resolution alone, wide vessels come out hollow or are missed

SAMPLES = {
    "two-photon": Sample("mouse brain, two-photon microscopy", True, _TEIKARI, "MIT", _WIDE, _BOTH),
    "two-photon-map": Sample("the same block, vessels marked by hand", False, _TEIKARI, "MIT", _WIDE),
    "light-sheet": Sample(
        "mouse cortex, light-sheet microscopy", True,
        "VesselExpress, Spangenberg et al., https://zenodo.org/records/6025935", "CC BY 4.0",
    ),
    "mra": Sample(
        "arteries at the base of a human brain, MR angiography", True,
        "OpenNeuro ds003949, https://openneuro.org/datasets/ds003949", "CC0",
    ),
    "mra-head": Sample(
        "whole human head, MR angiography", True,
        "OpenNeuro ds003949, https://openneuro.org/datasets/ds003949", "CC0",
        model="vesselsim",
        url="https://s3.amazonaws.com/openneuro.org/ds003949/sub-000/ses-20110101/anat/sub-000_ses-20110101_angio.nii.gz",
        sha256="8e1e772825aafbdf898e0c06e9482640098d9722514b59566957bc3ff22cc2b2", megabytes=28,
    ),
    "mra-kitware": Sample(
        "whole human head, MR angiography, from the data of the VascGraph paper", True,
        "Healthy MR Database of the CASILab, UNC, at Kitware, https://marron.web.unc.edu/brain-artery-tree-data/",
        "UNC terms: research, teaching and medical development; do not pass it on; cite the source",
        model="vesselsim",
        url="https://data.kitware.com/api/v1/item/58a373008d777f0721a64e07/download",
        sha256="a1102e44506abfbe2961cdbf1e4fc5398ee3af5c6fbb7e212681117f1f487ba5", megabytes=26, ending=".mha",
        brain=(36, 235, 217, 87, 168, 135),
    ),
}  # fmt: skip


def sample(name: str = "two-photon", progress: Callable[[str, int, int], None] | None = None) -> Volume:
    """One of the sample scans, as a :class:`Volume`. ``vascgraph.SAMPLES`` lists them.

    A raw one goes to :func:`segment` first. ``"two-photon-map"`` goes straight to :func:`extract`.
    """
    s = _sample(name)
    if s.url:
        volume = read_volume(_download(name, s, progress))
    else:
        with as_file(files(__package__) / "data" / f"{name}.nii.gz") as path:
            volume = read_volume(path)
    volume.name = name
    return volume


def sample_mask(name: str) -> Volume | None:
    """A brain mask for a sample of a whole head, for ``segment(..., mask=...)``. None for the other samples.

    For ``"mra-head"`` it follows the brain. For ``"mra-kitware"`` it is an ellipsoid of about the size of the brain,
    so a little of the scalp can stay and a few vessels at the border can be missing.
    """
    s = _sample(name)
    if s.brain:
        scan = sample(name)
        ranges = zip(np.ogrid[tuple(slice(n) for n in scan.data.shape)], s.brain[:3], s.brain[3:])
        inside = sum(((i - centre) / half) ** 2 for i, centre, half in ranges) <= 1
        return Volume(inside.astype(np.uint8), scan.spacing, scan.unit, f"{name} mask")
    file = files(__package__) / "data" / f"{name}-mask.nii.gz"
    if not file.is_file():
        return None
    with as_file(file) as path:
        return read_volume(path)


def _sample(name) -> Sample:
    if name not in SAMPLES:
        raise ValueError(f"unknown sample {name!r}. Available: {', '.join(SAMPLES)}")
    return SAMPLES[name]


def _download(name, s, progress) -> Path:
    path = cache_folder() / f"{name}-{s.sha256[:12]}{s.ending}"
    if path.is_file():
        return path
    warnings.warn(
        f"downloading {name} ({s.megabytes} MB) to {path}. Source: {s.source}. Licence: {s.licence}",
        stacklevel=3,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, part = tempfile.mkstemp(dir=path.parent, suffix=".part")
    try:
        digest, done = hashlib.sha256(), 0
        with os.fdopen(fd, "wb") as f, urllib.request.urlopen(s.url, timeout=60) as r:
            total = int(r.headers.get("Content-Length") or s.megabytes * 10**6)
            while chunk := r.read(1 << 20):
                f.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if progress:
                    progress("download", done, total)
        if digest.hexdigest() != s.sha256:
            raise OSError(f"the downloaded sample {name} is damaged or was changed; try again")
        os.replace(part, path)
    finally:
        if os.path.exists(part):
            os.unlink(part)
    return path
