---
title: Measure
parent: Guides
nav_order: 6
---

# Measure

The examples on this page use this graph:

```python
import numpy as np
import vascgraph

graph = vascgraph.extract("vessels.nii.gz")
```

All lengths are in `graph.unit`. Areas and volumes are in that unit squared and cubed.

## The whole graph

```python
graph.summary()       # nodes, edges, junctions, ends, loops, parts, total length, mean radius
graph.total_length
graph.n_loops
```

`mean_radius` in the summary is the mean over nodes. For the mean over vessel length, which does not depend on where the nodes
are, see [below](#mean-radius-by-length).

## Each vessel

`vessels()` splits the graph at its junctions and ends:

```python
vessels = graph.vessels()
first = vessels[0]
first["length"], first["mean_radius"], first["volume"], first["tortuosity"]
first["nodes"]        # node numbers, in order along the vessel
```

Tortuosity is the length of the vessel over the straight distance between its two ends. It is 1 for a straight vessel and infinite
for a closed loop.

## Tables in pandas

With pandas, from the `all` extra:

```python
nodes, edges, table = graph.to_pandas()
table.describe()                              # length, mean_radius, volume, tortuosity, links
long = table[table.length > 20]
```

Each row of `table` is a vessel, and the column `vessel` of `edges` says which one an edge belongs to.

## Mean radius by length

```python
length = np.array([v["length"] for v in vessels])
radius = np.array([v["mean_radius"] for v in vessels])
mean_radius = np.average(radius, weights=length)
```

## Thin vessels only

```python
thin = [v for v in vessels if v["mean_radius"] < 4]
share = sum(v["length"] for v in thin) / graph.total_length
```

## Vessel density

Length of vessels, and volume of vessels, for each unit of tissue. This takes the whole scan as tissue. If the scan also shows
something else, use the volume of the tissue alone.

```python
volume = vascgraph.read_volume("vessels.nii.gz")
tissue = np.prod(volume.data.shape) * np.prod(volume.spacing)

length_density = graph.total_length / tissue
volume_fraction = sum(v["volume"] for v in vessels) / tissue
junction_density = len(graph.junctions) / tissue
```

## Distance to the nearest vessel

For points in the tissue, such as cells, as x, y, z in the unit of the graph:

```python
from scipy.spatial import cKDTree

fine = graph.resample(1)
cells = np.array([[20.0, 30.0, 40.0], [50.0, 50.0, 50.0]])
distance, nearest = cKDTree(fine.positions).query(cells)
to_wall = distance - fine.radii[nearest]
```

Resampling first matters here, because otherwise the nearest node can be some way off the nearest point of the centreline.

## The largest connected part

A vessel map with gaps gives a graph in several parts. `largest_part` makes a new graph with only the main vessel tree, which is the
part with the greatest total vessel length, and leaves out the pieces that are not connected to it. The graph it starts from does
not change.

```python
largest = graph.largest_part()
largest.info["largest_part"]                    # how many parts there were, and the share of the length that was kept
```

Look at that share before you use the result. When it is low, the gaps have cut off real vessels, not only small pieces.

Many small parts usually mean gaps in the vessel map, not separate vessels.

## Paths through the network

With NetworkX, from the `all` extra:

```python
import networkx as nx

network = graph.to_networkx()
start, end = graph.ends[:2].tolist()
path = nx.shortest_path(network, start, end, weight="length")
```

## How good is a graph?

`compare` scores a graph against a known one of the same volume, for example one made from vessels marked by hand:

```python
by_hand = vascgraph.extract(vascgraph.sample("two-photon-map"), margin=24)
coarse = vascgraph.extract(vascgraph.sample("two-photon-map"), margin=24, grid=2)
score = vascgraph.compare(coarse, by_hand)
print(f"{score['recall']:.0%} found, {score['precision']:.0%} right")
```

| Name | Meaning |
|---|---|
| `recall` | Share of the known vessel length that the graph found |
| `precision` | Share of the length of the graph that lies on a known vessel |
| `f1` | The two in one number |
| `distance` | Mean distance between the centrelines, where they agree |
| `radius_error` | Mean difference of the radii there, as a share of the known radius |
| `radius_rmse` | Root mean square difference of the radii there, in the unit of the graphs |
| `junction_recall`, `junction_precision` | The same shares for branch points |
| `gfnr` | How far the known vessels are from the graph: 0 on the line, near 1 where the graph has nothing |
| `gfpr` | How far the graph is from the known vessels |
| `cfnr` | Share of the known vessels whose connection is missing in the graph |
| `cfpr` | Share of the vessels of the graph whose connection does not exist |

Two places count as the same when they are closer than the known vessel radius, or 2 voxels for thin vessels. `tolerance=` sets
another distance. Give it when you compare several methods or studies, and write it down with the scores.

The known graph can come from VascGraph, from an `.swc` file (`vascgraph.load("known.swc")`), from
[NetworkX](python.md#vesselgraph), or from your own arrays: `vascgraph.VesselGraph(positions, radii, edges, unit="um")`. Both graphs
need the same unit and the same origin, which is the centre of the first voxel. From a terminal:

```
vascgraph compare graph.npz known.swc --tolerance 5
```

### The measures of the paper

The [paper](cite.md) scores graphs with NetMets, the radius error and DIADEM.

- **NetMets** ([Mayerich et al. 2012](https://doi.org/10.1186/1471-2105-13-S8-S7)) is `gfnr`, `gfpr`, `cfnr` and `cfpr`, and 0 is
  best. The first two are the mean of 1 - exp(-d² / 2σ²) along the vessels, where d is the distance to the other graph and σ the
  tolerance. For the last two, branch points and ends are paired between the graphs. A vessel is right when it is part of a
  connection between two paired points that both graphs have, along the same way. A branch point that only one graph has does not
  make the vessels through it wrong. A vessel whose end the graph does not have within the tolerance does count as wrong.
- **The radius error** (MAP) is `radius_error`, as a share and not in percent.
- **DIADEM** ([Gillette et al. 2011](https://doi.org/10.1007/s12021-011-9117-y)) is for trees, such as the arteries behind one inlet,
  and 1 is best. `vascgraph.diadem` runs the original program, which needs Java. Its two files are in
  [`legacy/VascGraph/GraphValidation`](https://github.com/Damseh/VascularGraph/tree/master/legacy/VascGraph/GraphValidation):

<!-- not run -->
```python
score = vascgraph.diadem(graph, known, root=(12.0, 40.5, 8.0), program="DiademMetric.jar")
```

These numbers differ from those of the first version, which scored branch points and ends only, left out the largest distances, and
rescaled the radii of each graph before comparing them. Do not mix scores of both versions in one table.

## Before you compare groups

- Use the same installation, model and settings for all scans.
- Vessels that are cut by the edge of the scan count as ends. Compare scans of the same size, or leave out ends near the edge.
- Radii of vessels that are only one or two voxels wide are uncertain, because the vessel map itself is.
- Check a few slices of every scan. An error in the vessel map changes junctions and loops more than it changes the total length.
