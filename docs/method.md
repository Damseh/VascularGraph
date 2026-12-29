---
title: How the method works
parent: Reference
nav_order: 4
---

# How the method works

VascGraph starts with a dense graph that fills the vessels and lets it shrink onto their middle. The idea and its mathematics are
in the paper by [Damseh and others](cite.md). Version 1.0 is a new implementation of it, with more steps at the end.

## The steps

1. **Read.** The vessel map is read block by block, with an overlap. Voxels with unequal sides are resampled to cubes.
2. **Starting graph.** Every vessel voxel is linked to its neighbours. To save time, small groups of touching voxels take the
   first contraction steps together. Vessels that do not touch are never joined.
3. **Contraction.** In each step, every node moves towards an average of its neighbours, weighted by distance and by vessel radius,
   while a third term holds it near its place. The graph shrinks across the vessel and not along it. Nodes that meet become one.
   This goes on until few small loops are left.
4. **Joining the blocks.** Links across a block border come from the voxels on both sides, so the connected parts are those of the
   whole vessel map.
5. **Refinement.** The small loops that are left are closed, and what remains is a line graph.
6. **Recentring.** Side branches pull thick vessels off their middle, and free ends shrink. Nodes move back to the middle of the
   vessel, and free ends grow until the vessel closes. The depth may vary by half
   a voxel on the way, so that vessels two to three voxels wide are followed to their ends.
7. **Accuracy steps.** The radius is measured as that of a circle with the same area as the vessel section. Short branches that were
   lost are found again, false ones are removed, and branch points are placed where the axes of the vessels meet. `accuracy=False`
   leaves these out.

The contraction and the refinement (steps 3 and 5) are those of the paper. The faster start, the work in blocks, and steps 6 and 7
are new in version 1.0.

## Settings of the contraction

These are for experiments. The defaults fit most volumes, and the settings in [Make the graph](graph.md#settings) matter more.

```python
import vascgraph

settings = vascgraph.Settings(speed=0.05, stop=0.001)
graph = vascgraph.extract("vessels.nii.gz", settings=settings)
```

| Setting | Default | Meaning |
|---|---|---|
| `speed` | 0.05 | How strongly a node is held in place in each step |
| `distance` | 0.5 | Weight of the neighbours by distance |
| `medial` | 0.5 | Weight of the neighbours by radius, which pulls towards the vessel middle |
| `angle` | 10 | A node is on the centreline when its links are this straight, in degrees |
| `stop` | 0.002 | Contraction ends when the area of small loops, for each vessel voxel, is below this |
| `free_steps` | 3 | Steps taken before the stop rule is checked |
| `polygon_area` | 50 | Loops with a smaller area than this are closed |
| `polygon_size` | 10 | Loops with fewer nodes than this may be closed |

`polygon_area` and `polygon_size` decide which loops survive. If true loops of capillaries go missing, make them smaller.

## Limits

- The graph is as good as the vessel map. Gaps in the map are gaps in the graph, and vessels that touch are joined.
- Vessels are described by one radius at each point, so a flat vessel gets the radius of a circle with the same area.
- Side branches that leave within about half a vessel radius of each other share one branch point.
