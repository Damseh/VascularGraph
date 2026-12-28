"""Many scans with the same settings, and one table of results. Start it again after a stop: finished scans are kept."""

from pathlib import Path

import vascgraph

# make a small folder of scans to work on; use your own folder instead
scans = Path("results") / "scans"
scans.mkdir(parents=True, exist_ok=True)
whole = vascgraph.sample("two-photon-map")
for k in range(3):
    part = vascgraph.Volume(whole.data[:, 90 * k : 90 * k + 100, 140:], whole.spacing, whole.unit)
    if not (scans / f"mouse_{k + 1}.nii.gz").exists():
        vascgraph.save_volume(part, scans / f"mouse_{k + 1}.nii.gz")

# add segment="vesselfm" when the scans are raw images
rows = vascgraph.process_folder(scans, "results/graphs", report=lambda row: print(row["name"], row["status"]))

for row in rows:
    print(f"{row['name']}: {row['junctions']} junctions, {row['total_length']:.0f} {row['unit']} of vessel")
print("table: results/graphs/summary.csv")
