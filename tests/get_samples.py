"""Download the public files for test_real_files.py (about 800 MB): python get_samples.py FOLDER"""

import json
import shutil
import sys
import urllib.parse
import urllib.request
from pathlib import Path

# name here, Zenodo record, part of the file name there
SAMPLES = [
    ("czi.czi", 15839799, "COT01-001Z"),
    ("nd2.nd2", 18027050, "dorsal"),
    ("lif.lif", 13837146, "3.lif"),
    ("oir.oir", 12773657, "4Z_5L"),
    ("oib.oib", 7080902, ".oib"),
    ("ims.ims", 14212791, "vascular rich"),
    ("lsm.lsm", 24875367, "Image6.lsm"),
    ("am.am", 5154022, "specimen2_labels"),
    ("mnc.mnc", 18601298, "striatum-DBM-template.mnc"),
    ("dicom.zip", 18927128, "CT-Supine"),
]

if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    for name, record, part in SAMPLES:
        if (folder / name).exists():
            continue
        with urllib.request.urlopen(f"https://zenodo.org/api/records/{record}") as r:
            key = next(f["key"] for f in json.load(r)["files"] if part in f["key"])
        print(name, "from", key)
        url = f"https://zenodo.org/api/records/{record}/files/{urllib.parse.quote(key)}/content"
        with urllib.request.urlopen(url) as r, open(folder / f"{name}.part", "wb") as o:
            shutil.copyfileobj(r, o)
        (folder / f"{name}.part").rename(folder / name)
