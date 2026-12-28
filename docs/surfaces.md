---
title: Smooth 3D surfaces
parent: Guides
nav_order: 6
---

# Smooth 3D surfaces

`surface` makes the vessel walls as one closed triangle mesh, for figures, 3D printing and simulation.

```python
import vascgraph

graph = vascgraph.extract("vessels.nii.gz")
walls = graph.surface()
walls.save("vessels.glb")
print(walls)
```

```
vascgraph vessels.nii.gz graph.csv --surface vessels.glb
```

| Ending | Holds | Opens in |
|---|---|---|
| `.glb` | Shape and colours. The middle of the mesh is moved to zero | PowerPoint, Blender, web pages |
| `.ply` | Shape, colours, radius and vessel number, in the coordinates of the graph | ParaView, MeshLab, Python |
| `.stl` | Shape alone, in the coordinates of the graph | 3D printing, simulation |

> **Measure on the graph, not on the surface.** The surface follows a smoothed centreline and a smoothed radius with round
> cross-sections, so it is close to the graph but not the same.

## Settings

```python
walls = graph.surface(smooth=2)      # smoother
walls = graph.surface(smooth=0)      # the measured lines and radii
walls = graph.surface(fillet=0)      # sharp corners where vessels branch
walls = graph.surface(detail=0.4)    # smaller triangles, a larger file
```

`fillet` rounds the corners where vessels branch, as a share of the vessel radius. `graph.smooth()` gives the smoothed centreline
itself, as a graph with the same nodes and edges.

## The mesh in Python

```python
walls.points       # x, y, z of each point, in the unit of the graph
walls.triangles    # three point numbers for each triangle
walls.normals, walls.radii, walls.vessel   # for each point
walls.area, walls.volume
```
