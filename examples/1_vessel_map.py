"""A vessel map (an image that is segmented already) to a graph."""

from pathlib import Path

import vascgraph

scan = vascgraph.sample("two-photon-map")  # or vascgraph.read_volume("your_vessels.nii.gz")
print(scan)

# the margin should be at least the largest vessel radius, in voxels
graph = vascgraph.extract(scan, margin=24)
print(graph)

# each vessel between two branch points
vessels = sorted(graph.vessels(), key=lambda v: v["length"], reverse=True)
print("the three longest vessels:")
for v in vessels[:3]:
    print(f"  length {v['length']:.0f} {graph.unit}, mean radius {v['mean_radius']:.1f} {graph.unit}")

folder = Path("results")
folder.mkdir(exist_ok=True)
graph.save(folder / "vessels.csv")  # tables for Excel or R
graph.save(folder / "vessels.npz")  # to read back with vascgraph.load
graph.surface().save(folder / "vessels.glb")  # smooth walls for PowerPoint or Blender
print("saved in", folder.resolve())

# to look at it in the browser:
# window = vascgraph.view(scan, graph)
# input("press Enter to close")
