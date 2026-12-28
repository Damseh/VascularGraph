---
title: Output files
parent: Reference
nav_order: 3
---

# Output files

`graph.save(path)` writes the graph, and the ending sets the format. The command line and the browser interface write the same
files.

| Ending | Use it for | Read it with |
|---|---|---|
| `.npz` | Keeping everything | `vascgraph.load`, NumPy |
| `.csv` | Excel, R, MATLAB, statistics | anything |
| `.json` | Other programming languages, web pages | `vascgraph.load`, any JSON reader |
| `.graphml` | Gephi, Cytoscape and similar programs. Needs NetworkX | NetworkX, graph programs |
| `.vtp` | 3D views and further work in ParaView | ParaView, VTK |
| `.swc` | Tools for trees, such as those for neurons | tree programs |

Nodes are numbered from 0. Positions are x, y, z from the centre of the first voxel, in the unit of the graph.

The browser interface also saves `NAME_edits.json` when you [changed something by hand](editing.md#make-the-same-changes-again).

## Tables

`graph.save("vessels.csv")` writes two tables. The unit is part of the column names, here `um`.

`vessels_nodes.csv`, one row for each node:

| Column | Meaning |
|---|---|
| `id` | Number of the node |
| `x_um`, `y_um`, `z_um` | Position |
| `radius_um` | Vessel radius |
| `degree` | Number of edges at the node: 1 is a vessel end, 3 or more a junction |

`vessels_edges.csv`, one row for each edge:

| Column | Meaning |
|---|---|
| `a`, `b` | The two nodes |
| `length_um` | Distance between them |

The browser interface and `process` also save a table with one row for each vessel between branch points. Its columns are `vessel`, `length_um`,
`mean_radius_um`, `volume_um3`, `tortuosity` and `links`, the number of edges.

## .npz and .json

`vascgraph.load` reads these back, and also trees in `.swc` files from any program. Both hold `positions`, `radii`, `edges`, `unit` and `info`. In the `.npz` file, `info` is text in JSON form.

```python
import json
import numpy as np
import vascgraph

vascgraph.extract("vessels.nii.gz").save("graph.npz")

with np.load("graph.npz") as f:
    positions, radii, edges = f["positions"], f["radii"], f["edges"]
    info = json.loads(str(f["info"]))
```

## Directed graphs

A graph with [blood flow directions](flow.md) is saved with them. Only `.npz` and `.json` keep everything.

| File | Holds in addition |
|---|---|
| `.npz`, `.json` | `levels`, `carries`, `certain`, `flow`, `pressure`, and in `info` the `sources`, `sinks` and `openings` with the reasons |
| `_nodes.csv` | `role` ("source", "sink" or empty), `level`, `pressure` |
| `_edges.csv` | `from` and `to` in place of `a` and `b`, then `level`, `carries`, `certain`, `flow` |
| `_vessels.csv` from the browser | `from`, `to`, `level`, `carries`, `certain`, `flow` |
| `.graphml` | Directed edges, with the columns of the tables |
| `.vtp` | The same for points and lines. Each line runs with the blood. `role` is 1 at a source and -1 at a sink |
| `.swc` | The tree starts at a source. The rest does not fit in this format |

`carries` and `certain` are 1 for yes and 0 for no in the tables. `flow` is a share of all the blood, from 0 to 1, and is left out when
there are no sinks.

## .graphml

The nodes have `x`, `y`, `z` and `radius`, and the edges have `length`.

## .vtp

One line for each vessel. The points have `radius` and `degree`, and the lines `length` and `mean_radius`. In ParaView, the filter
**Tube** with `radius` draws the vessels.

## .swc

One row for each node: number, type (always 0), x, y, z, radius, and the number of its parent. Lengths are in micrometres when the
unit of the graph is known. An `.swc` file cannot hold loops, so each loop is opened by leaving out one edge, and a warning says how
many.

## Names of the files from process, batch and demo

`process`, `process_folder`, `vascgraph batch` and `vascgraph demo` name the files after the scan:

| File | `save` name |
|---|---|
| `scan_graph.npz`, `.json`, `.graphml`, `.vtp`, `.swc` | the ending |
| `scan_nodes.csv` and `scan_edges.csv` | `csv` |
| `scan_vessels.csv`, one row for each vessel | `vessels` |
| `scan_surface.glb`, `.ply`, `.stl` | the ending |
| `scan_map.nii.gz`, the vessel map when it was made in this run | `map` |

`summary.csv` has one row for each scan, with `status`, `error`, the run time and the numbers of `graph.summary()`.

## Vessel maps

`vascgraph.save_volume(volume, "vessels.nii.gz")` writes a volume as NIfTI, with its voxel size.

## Surfaces

`.glb`, `.ply` and `.stl` files are described in [Smooth 3D surfaces](surfaces.md).
