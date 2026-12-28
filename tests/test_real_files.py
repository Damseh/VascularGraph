"""Public sample files of the formats that no free program can write.

They are too large to ship. tests/get_samples.py downloads them; then set VASCGRAPH_SAMPLES to their folder.
"""

import os
import sys
from pathlib import Path

import pytest

from vascgraph import ChoiceNeeded, read_volume

FOLDER = os.environ.get("VASCGRAPH_SAMPLES")
pytestmark = pytest.mark.skipif(not FOLDER, reason="VASCGRAPH_SAMPLES is not set")
new = pytest.mark.skipif(sys.version_info < (3, 12), reason="needs Python 3.12")

# file, options, size z y x, spacing, unit, highest voxel of the middle slice
FILES = [
    pytest.param("czi.czi", {}, (59, 800, 800), (0.104703, 0.104703, 0.4), "um", 406, marks=new),
    ("nd2.nd2", {}, (100, 896, 512), (2.48592, 2.48592, 4.16323), "um", 3556),
    ("lif.lif", dict(image=0), (173, 1024, 1024), (0.4329, 0.4329, 1.9988), "um", 255),
    pytest.param("oir.oir", dict(channel=2), (4, 512, 512), (0.31074, 0.31074, 2.67), "um", 14341, marks=new),
    ("oib.oib", dict(channel=1), (6, 1024, 1024), (0.206798, 0.206798, 0.51), "um", 4095),
    ("ims.ims", dict(channel="Autofluorescence"), (118, 404, 349), (1.51, 1.51, 5), "um", 6186),
    ("am.am", {}, (434, 1196, 933), (0.166603, 0.166603, 0.599999), "unit", 3),
    ("mnc.mnc", {}, (96, 191, 126), (0.1, 0.1, 0.1), "mm", 6.587469),
    ("dicom.zip", {}, (193, 512, 512), (0.976562, 0.976562, 3), "mm", 943),
]


@pytest.mark.parametrize(("name", "options", "shape", "spacing", "unit", "top"), FILES)
def test_real_file(name, options, shape, spacing, unit, top):
    v = read_volume(Path(FOLDER) / name, **options)
    assert v.data.shape == shape
    assert v.spacing == pytest.approx(spacing, rel=1e-4) and v.unit == unit
    assert v.data[shape[0] // 2].max() == pytest.approx(top)


def test_real_time_series():
    f = Path(FOLDER) / "lsm.lsm"
    with pytest.raises(ValueError):
        read_volume(f)
    v = read_volume(f, time="z")
    assert v.data.shape == (225, 512, 512) and v.spacing is None


def test_real_channels_have_names():
    with pytest.raises(ChoiceNeeded) as e:
        read_volume(Path(FOLDER) / "ims.ims")
    assert e.value.choices == ["Autofluorescence", "YOPRO1", "CD31", "CXCL12", "Perillipin"]
