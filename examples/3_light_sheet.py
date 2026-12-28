"""A raw light-sheet block of mouse cortex, step by step."""

from pathlib import Path

import vascgraph

folder = Path("results")
folder.mkdir(exist_ok=True)

scan = vascgraph.sample("light-sheet")
print(scan)

vessels = vascgraph.segment(scan, model="vesselfm")  # a lower threshold=0.3 finds more, and more background
vascgraph.save_volume(vessels, folder / "light-sheet_map.nii.gz")  # look at this before you trust the graph
print(f"{vessels.data.mean():.1%} of the volume is vessel")

graph = vascgraph.extract(vessels)
graph.save(folder / "light-sheet.npz")
print(graph)

size = 1.0
for n, s in zip(vessels.data.shape[::-1], vessels.spacing):
    size *= n * s / 1000  # um to mm
print(f"vessel length density: {graph.total_length / 1000 / size:.0f} mm per cubic mm")
