---
title: Smooth 3D surfaces
parent: Guides
nav_order: 7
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

## For simulation

```python
graph = vascgraph.extract(vascgraph.sample("two-photon-map"), margin=24)
print(graph.surface().check())
```

```
{'ok': True, 'open_edges': 0, 'crossings': 0, 'empty': 0, 'parts': 7, 'loops': 8}
```

`ok` means that the mesh is closed, that every edge has exactly two triangles, and that no triangles pass through each other. A
mesher such as TetGen needs this to fill the vessels with volume elements. The triangles have about equal sides, and they get smaller
in thin vessels and in narrow gaps.

- **Radius.** The corners lie slightly outside the round wall and the middles of the triangles slightly inside, so that
  the cross-section and the volume are right, also with large triangles.
- **Vessels that pass close by.** Without a branch point in the graph they stay separate: both are drawn a little thinner there, so
  that a gap of about a quarter of the thinner radius remains. When two vessels overlap by more than 40%, they are drawn as one.
- **Loops and parts.** A loop that is smaller than the vessels around it closes up, so there can be fewer loops than in the graph. Two
  separate parts that overlap by far become one. Where two sides of a vessel almost touch over a long way, tiny holes can remain
  between them. The mesh is still valid, but `loops` is then higher than `graph.n_loops`.
- **Ends.** Every vessel end is closed with a round cap. Cut the caps off in your mesher where blood should flow in and out.

## Settings

```python
walls = graph.surface(smooth=2)      # smoother
walls = graph.surface(smooth=0)      # the measured lines and radii
walls = graph.surface(fillet=0)      # almost sharp corners where vessels branch
walls = graph.surface(detail=0.4)    # smaller triangles, a larger file
walls = graph.surface(detail=1)      # larger triangles, a smaller file
```

`detail` is the side of the triangles as a share of the vessel radius. Above 1.1 they do not get larger, because a vessel would no
longer be round. `fillet` rounds the corners where vessels branch, as a share of the vessel radius. `graph.smooth()` gives the smoothed centreline
itself, as a graph with the same nodes and edges.

## The mesh in Python

```python
walls.points       # x, y, z of each point, in the unit of the graph
walls.triangles    # three point numbers for each triangle
walls.normals, walls.radii, walls.vessel   # for each point
walls.area, walls.volume
```
