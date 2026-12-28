---
title: Quick start
nav_order: 3
---

# Quick start

This page makes a first graph in a few minutes. It assumes that VascGraph is [installed](install.md).

## Test it

```
vascgraph check
vascgraph demo
```

The first command says whether the installation works. The second makes a graph from a real scan of a mouse brain that comes with
VascGraph, and saves the files in the folder `vascgraph-demo`. [Samples and quick test](samples.md) has more scans.

## In the browser

```
vascgraph app
```

Press **Try an example**, then **Make graph**. Turn the vessels with the mouse and click one to measure it.
[Browser interface](browser.md) explains the rest.

## In Python

This makes a small vessel tree and turns it into a graph:

```python
import vascgraph

volume, truth = vascgraph.synthetic_vessels()
graph = vascgraph.extract(volume, spacing=(1, 1, 1), unit="um")
print(graph)
```

```
VesselGraph(154 nodes, 154 edges, 4 junctions, 5 ends, 1 loops, 1 parts, length 279.3 um)
```

Measure each vessel between two branch points:

```python
for vessel in graph.vessels():
    print(f"length {vessel['length']:.1f}, radius {vessel['mean_radius']:.1f}")
```

Save the numbers as tables and the vessel walls as a 3D file, and look at the result:

```python
graph.save("tree.csv")                  # tree_nodes.csv and tree_edges.csv
graph.surface().save("tree.glb")        # opens in PowerPoint and Blender
window = vascgraph.view(volume, graph)  # opens the browser interface
```

## With your own scan

**A vessel map**, which is a volume where the vessels are already marked:

```python
graph = vascgraph.extract("vessels.nii.gz")
```

**A raw image**, where the vessels must be found first. This needs the `segment` extra, and it downloads a model on first use:

```python
vessels = vascgraph.segment("raw.nii.gz")
vascgraph.save_volume(vessels, "vessels.nii.gz")   # to check it in an image viewer
graph = vascgraph.extract(vessels)
```

**All steps in one call**, with the files saved in a folder:

```python
result = vascgraph.process("raw.nii.gz", "results", segment="vesselfm")
```

Always look at the vessel map before you trust the graph.

## From the command line

```
vascgraph vessels.nii.gz graph.csv
vascgraph raw.nii.gz graph.csv --segment vesselfm --save-vessels vessels.nii.gz
```

## Next

- [Open your images](input.md): file types, channels and voxel size.
- [Make the graph](graph.md): what the graph holds and the settings that matter.
- [Measure](measuring.md): from the graph to the numbers for your study.
