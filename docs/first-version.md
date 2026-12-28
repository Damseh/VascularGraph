---
title: Coming from the first version
nav_order: 8
---

# Coming from the first version

Version 1.0 is a full rewrite with new names. The first version (0.1.0) is kept unchanged on the
[`original-version`](https://github.com/Damseh/VascularGraph/tree/original-version) branch and in the
[`legacy`](https://github.com/Damseh/VascularGraph/tree/master/legacy) folder. pip treats both as the same package, so use a new
environment for version 1.0.

## The same work in both

First version:

<!-- not run -->
```python
from VascGraph.GraphIO import ReadStackMat
from VascGraph.Skeletonize import Skeleton

volume = ReadStackMat("synth1.mat").GetOutput()
skeleton = Skeleton(label=volume, speed_param=0.05, dist_param=0.5, med_param=0.5)
skeleton.Update()
graph = skeleton.GetOutput()
```

Version 1.0:

<!-- legacy file -->
```python
import vascgraph

graph = vascgraph.extract("synth1.mat")
```

## Names

| First version | Version 1.0 |
|---|---|
| `ReadStackMat(path).GetOutput()` | `read_volume(path)` |
| `Skeleton(label=...)`, `Update()`, `GetOutput()` | `extract(volume)` |
| `speed_param` | `Settings(speed=...)` |
| `dist_param` | `Settings(distance=...)` |
| `med_param` | `Settings(medial=...)` |
| `degree_threshold` | `Settings(angle=...)` |
| `stop_param` | `Settings(stop=...)` |
| `n_free_iteration` | `Settings(free_steps=...)` |
| `area_param`, `poly_param` | `Settings(polygon_area=..., polygon_size=...)` |
| Making patches and stitching them | Not needed. `extract` works block by block by itself |
| `ValidateNetMets(true, graph).GetScores()` | `compare(graph, true)`: `gfnr`, `gfpr`, `cfnr`, `cfpr` |
| `ValidateRadius(graph, true).GetScores()` | `compare(graph, true)`: `radius_error`, `radius_rmse` |
| `ValidateDiadem(true, graph).GetScores()` | `diadem(graph, true)` |
| `GraphPlot`, `StackPlot` and the desktop window | `view(volume, graph)` |

## What is different

- The result is a `VesselGraph` and not a NetworkX graph. `graph.to_networkx()` gives you one, and
  `VesselGraph.from_networkx(old_graph)` takes a graph of the first version.
- Lengths and radii are in real units when the voxel size is known.
- The graph is not the same node by node, and radii differ, because version 1.0 measures them on the vessel section. Do not mix
  results of both versions in one study.

## What is not in version 1.0

Directed graphs with vessel types, the blood flow and oxygen simulations, and the readers for graphs of other programs are only in the
first version.
