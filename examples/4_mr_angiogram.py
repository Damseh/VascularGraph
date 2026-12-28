"""A raw MR angiogram of the arteries at the base of the brain."""

import vascgraph

scan = vascgraph.sample("mra")  # or vascgraph.read_volume("folder_of_dicom_files")
print(scan)

result = vascgraph.process(
    scan,
    "results",
    segment="vesselfm",
    node_spacing=1,  # nodes 1 voxel apart along each vessel
    save=("npz", "csv", "vessels", "map", "vtp", "glb"),
)
graph = result.graph
print(graph)

radius = graph.radii[graph.edges].mean(axis=1)
for low, high in ((0, 0.5), (0.5, 1), (1, 10)):
    length = graph.edge_lengths[(radius >= low) & (radius < high)].sum()
    print(f"radius {low} to {high} mm: {length:.0f} mm of vessel")
print("files:", *result.files, sep="\n  ")
