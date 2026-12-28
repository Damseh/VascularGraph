"""VascGraph as one step of your own program: your segmentation before it, other packages after it.

Needs: pip install networkx pandas
"""

import networkx as nx
import numpy as np
from scipy import ndimage
from scipy.sparse.csgraph import dijkstra

import vascgraph


def my_segmentation(scan):
    """Any function that takes a vascgraph.Volume and returns a vessel map of the same shape."""
    smooth = ndimage.gaussian_filter(scan.data.astype(float), (0.5, 1, 1))
    found = smooth > 30
    label, _ = ndimage.label(found)
    large = np.bincount(label.ravel()) >= 200  # in voxels
    large[0] = False  # the background
    return large[label]


scan = vascgraph.sample("two-photon")
result = vascgraph.process(scan, segment=my_segmentation, extract_options=dict(margin=24))
graph = result.graph  # nothing is saved, because no folder was given
print(graph)

# NumPy: positions, radii and edges are plain arrays
print("mean radius", graph.radii.mean().round(2), graph.unit)

# pandas: one table for nodes, for links and for vessels between branch points
nodes, edges, vessels = graph.to_pandas()
print(vessels.describe().round(2))

# SciPy: the shortest way through the vessels from the first node to all others
lengths = dijkstra(graph.to_scipy(), indices=0)
print("farthest reachable node:", round(lengths[np.isfinite(lengths)].max(), 1), graph.unit, "away")

# NetworkX: any graph algorithm, and back again
g = graph.to_networkx()
largest = g.subgraph(max(nx.connected_components(g), key=len))
main_part = vascgraph.VesselGraph.from_networkx(largest)
print("largest connected part:", main_part)

# files for other programs: ParaView (.vtp), tree tools (.swc), Gephi and Cytoscape (.graphml)
main_part.save("vessels.vtp")
