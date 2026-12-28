---
title: Use it in your code
parent: Guides
nav_order: 7
---

# Use it in your code

VascGraph is a normal Python package with type hints. The three main steps are three functions, and you can replace any of them:

```
read_volume(path) -> Volume      segment(volume) -> Volume      extract(volume) -> VesselGraph
```

## One call for all steps

`process` reads a scan, finds the vessels when you name a model, makes the graph and saves the results:

```python
import vascgraph

result = vascgraph.process("vessels.nii.gz", "results")
result.graph        # the VesselGraph
result.vessels      # the vessel map
result.files        # what was saved
```

For a raw image, add `segment="vesselfm"`. Without a folder, nothing is saved. `save=` chooses the files, such as
`save=("npz", "vtp", "glb")`, and [Output files](files.md) describes them. Settings of the single steps go in as dicts:

<!-- needs weights -->
```python
result = vascgraph.process(
    "raw.nii.gz", "results",
    segment="vesselfm",
    segment_options=dict(threshold=0.4),
    extract_options=dict(margin=24),
    largest_part=True,            # without the small separate pieces
    node_spacing=1,
)
```

## Your own data and your own model

`extract` takes any 3D NumPy array with the axes z, y, x, so the vessel map can come from your own code:

```python
import numpy as np
import vascgraph

def my_model(image):
    return image > 0.5            # your segmentation, as an array of the same shape

image = np.zeros((40, 50, 60), np.float32)      # z, y, x
image[:, 20:28, 20:28] = 1
graph = vascgraph.extract(my_model(image), spacing=(0.5, 0.5, 2), unit="um")   # x, y, z
```

`process` and `process_folder` also take your function as `segment`. It gets a `Volume` and returns the vessel map:

```python
result = vascgraph.process("raw.nii.gz", segment=lambda scan: scan.data > 500)
```

## The graph in other libraries

The graph is made of plain NumPy arrays: `positions`, `radii` and `edges`.

- **NetworkX:** `graph.to_networkx()`, with `x`, `y`, `z` and `radius` on the nodes and `length` on the edges.
  `VesselGraph.from_networkx(g)` goes back.
- **pandas:** `nodes, edges, vessels = graph.to_pandas()`.
- **SciPy:** `graph.to_scipy()`, a sparse matrix of edge lengths for `scipy.sparse.csgraph`.
- **ParaView and VTK:** `graph.save("graph.vtp")`, one line for each vessel with its radius.
- **Tools for trees,** such as those for neurons: `graph.save("graph.swc")`. Loops are opened, with a warning.
- **Programs that use z, y, x**, such as napari: `graph.positions[:, ::-1]`. Divide by the voxel size to get voxel numbers.
- **Your own graph** becomes a VascGraph graph with `VesselGraph(positions, radii, edges, unit="um")`. Then `resample`, `surface`,
  `vessels` and `view` work on it.

```python
from scipy.sparse.csgraph import dijkstra

network = graph.to_networkx()
back = vascgraph.VesselGraph.from_networkx(network)
nodes, edges, vessels = graph.to_pandas()
way = dijkstra(graph.to_scipy(), indices=0)     # length of the way from node 0 to every other node
voxels = graph.positions[:, ::-1] / np.array([2, 0.5, 0.5])

own = vascgraph.VesselGraph([[0, 0, 0], [10, 0, 0], [20, 5, 0]], [2, 2, 1.5], [[0, 1], [1, 2]], unit="um")
own.surface().save("own.stl")
```

## Many scans

`process_folder` runs `process` on every scan in a folder, with the same settings:

```python
rows = vascgraph.process_folder("scans", "results", report=lambda row: print(row["name"], row["status"]))
```

```
vascgraph batch scans --out results --segment vesselfm
```

- The folder of results gets the files of each scan and `summary.csv`, with one row for each scan.
- A scan that fails does not stop the others. Its row holds the error.
- When you start it again, finished scans are skipped, unless the scan or the settings changed. `overwrite=True` runs all again.
- Every file of a supported type and every subfolder counts as one scan, so slices or DICOM files of one scan go in their own
  subfolder. You can also give a list of paths.

To go on with the graphs, read them back with `vascgraph.load("results/name_graph.npz")`.

## Errors

VascGraph raises Python's own errors with a text that says what to do, so your own loop can go on after a bad file:

| Error | When |
|---|---|
| `vascgraph.ChoiceNeeded` | The file holds several channels, time points or images. `e.option` and `e.choices` say what to choose. It is a `ValueError`. |
| `ValueError` | The file is damaged or of an unknown type, or a setting is not possible |
| `TypeError` | The voxels are of a type that cannot be used |
| `FileNotFoundError`, `OSError` | The file is not there, or the disk is full |
| `ImportError` | A package is missing, such as PyTorch for `segment` |

Things that are not errors but need attention, such as a missing voxel size, are warnings (`UserWarning`). In a pipeline, you can
turn them into errors:

```python
import warnings

with warnings.catch_warnings():
    warnings.simplefilter("error", UserWarning)
    graph = vascgraph.extract("vessels.nii.gz")
```

## Progress and stopping

`extract` and `segment` call `progress(stage, done, total)`. An error raised in it stops the run, which gives you a stop button:

```python
import threading

stop = threading.Event()

def progress(stage, done, total):
    if stop.is_set():
        raise RuntimeError("stopped")

graph = vascgraph.extract("vessels.nii.gz", progress=progress)
```

## Clusters and shared computers

- Set `threads=` to the number of cores of your job. Otherwise all cores of the machine are used.
- Threads that wait for each other sleep, so several runs can share a machine. Set `OMP_WAIT_POLICY` before Python starts to choose
  otherwise.
- Set `VASCGRAPH_CACHE` to a folder that all machines can read, and run `vascgraph.download_weights()` once on a machine with
  internet.
- Set `TMPDIR` to a large, fast disk when your files are compressed.

## From other languages

Run the [command line](command-line.md) with `--quiet` and read the `.csv` or `.json` file. The program ends with 0 when it
worked and with another number when it did not, and writes the reason to the error output.
