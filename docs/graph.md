---
title: Make the graph
parent: Guides
nav_order: 4
---

# Make the graph

```python
import vascgraph

graph = vascgraph.extract("vessels.nii.gz")
print(graph.summary())
```

The input is a [vessel map](segmentation.md): every voxel above `threshold` (0 unless you change it) is vessel.

## What the graph holds

![A vessel map with its graph: nodes, edges, junctions, ends and a loop](images/graph-parts.png)

| Name | Holds |
|---|---|
| `graph.positions` | One row for each node: x, y, z, in `graph.unit`, from the centre of the first voxel |
| `graph.radii` | The vessel radius at each node |
| `graph.edges` | Pairs of node numbers |
| `graph.junctions` | Numbers of the nodes where vessels branch |
| `graph.ends` | Numbers of the nodes where a vessel ends |
| `graph.n_loops`, `graph.n_parts` | Number of loops, and of parts that are not connected to each other |
| `graph.info` | How the graph was made: the source, the voxel size, the run time and more |

Side branches that leave a vessel within about half its radius of each other share one junction, because a vessel map cannot
tell them apart from a true crossing.

## Settings

The defaults fit most volumes. These are the ones to know:

| Setting | Meaning |
|---|---|
| `margin=16` | Overlap around a block. **Raise it for thick vessels:** it should be at least the largest vessel radius, in working voxels. |
| `block=100` | Side of a block in working voxels. Smaller blocks need less memory. |
| `threads=None` | Processor threads. All of them by default. The result does not depend on this. |
| `accuracy=True` | Measures radii on the vessel section, recovers lost branches, removes false ones and places branch points. Without it, a crossing can be two or three nodes close together. |
| `grid=None` | Side of the cubic working voxels. A larger value is faster and loses thin vessels. |
| `settings=Settings(...)` | The contraction itself. See [How the method works](method.md#settings-of-the-contraction). |

## Equal node spacing

The method places nodes where it needs them, so their distances differ. `resample` makes a new graph with equal steps along each
vessel. The graph it starts from does not change.

![The same vessels with the nodes of the method, and with nodes 1 and 4 voxels apart](images/node-spacing.png)

```python
even = graph.resample(1)                 # 1 voxel apart; 0.5, 2 or any other value works too
even = graph.resample(5, voxels=False)   # 5 units of length apart
```

A vessel holds a whole number of steps, so the step in each vessel is the nearest one that fits. Junctions and vessel ends keep
their places.

## Only the main vessel tree

`graph.largest_part()` makes a new graph without the small pieces that are not connected to the largest part. See
[The largest connected part](measuring.md#the-largest-connected-part).

## Large volumes

The volume is read and worked on block by block, so it does not have to fit in memory. For this, save it in an uncompressed file,
such as `.nii`, `.nrrd` with raw encoding or `.raw`.

- If a run needs too much memory, make `block` smaller.
- To see how far a run is, pass a function as `progress`. An error raised in it stops the run:

```python
def show(stage, done, total):
    print(stage, done, "of", total)

graph = vascgraph.extract("vessels.nii.gz", progress=show)
```

- To try settings, cut out a part: `vascgraph.extract(volume.data[100:300, :, :], spacing=volume.spacing, unit=volume.unit)`.

## The same result every time

The same installed package gives the same graph every time, with any number of threads. Packages built with another compiler can
differ in a small number of nodes, because the last digits of their arithmetic differ. For a study, use one installation
throughout, and write down `vascgraph.__version__`.
