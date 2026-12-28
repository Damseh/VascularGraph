---
title: Samples and quick test
nav_order: 4
---

# Samples and quick test

## Does the installation work?

```
vascgraph check
```

tries each part of VascGraph on small data with a known answer. It takes a few seconds and downloads nothing.
`vascgraph check --segment` also finds vessels in a raw scan. This needs PyTorch and downloads a model once. In Docker, write
`docker run --rm vascgraph check`.

From Python, `vascgraph.check()` does the same and returns True when everything works.

## The samples

Four small scans of real vessels come with VascGraph, and two whole heads are downloaded when you ask for them:

| Name | What it is | Kind | Size in voxels (x, y, z) |
|---|---|---|---|
| `two-photon-map` | Mouse brain, vessels marked by hand | vessel map | 288 x 288 x 23 |
| `two-photon` | The same block as the microscope saw it | raw image | 288 x 288 x 23 |
| `light-sheet` | Mouse cortex, light-sheet microscopy | raw image | 160 x 160 x 128 |
| `mra` | Arteries at the base of a human brain, MR angiography | raw image | 176 x 160 x 70 |
| `mra-head` | A whole human head, MR angiography | raw image, 28 MB download | 350 x 448 x 160 |
| `mra-kitware` | A whole human head, MR angiography, from the data of the [paper](cite.md) | raw image, 26 MB download | 448 x 448 x 128 |

`vascgraph samples` lists them. They are data of other groups, with their own licences. Name the source when you show or use
them: [sources and licences](https://github.com/Damseh/VascularGraph/blob/master/src/vascgraph/data/SOURCES.md).
The terms of `mra-kitware` allow research, teaching and medical development. Do not pass that scan on.

`vascgraph.sample_mask("mra-head")` gives a brain mask for a whole head, which `vascgraph demo` uses too. For `mra-kitware` it is only a
rough outline, so a little of the scalp can stay and a few vessels at the border can be missing.

[Worked examples](worked-examples.md) shows results in pictures and in 3D.

## From scan to graph in one command

```
vascgraph demo
```

takes `two-photon-map`, makes the graph, and saves tables, a graph file and a 3D surface in the folder `vascgraph-demo`. It
needs no PyTorch. Name another sample, and a folder if you like:

```
vascgraph demo mra my-results
vascgraph demo light-sheet --view
```

`--view` opens the result in the [browser interface](browser.md).

The raw samples go through a segmentation model first. On four processor cores without a graphics card, `mra` took about 20 seconds,
`two-photon` and `light-sheet` about a minute, and a whole head several minutes. The small ones use vesselFM, whose
licence allows [research and non-commercial use only](segmentation.md#the-models).

## In Python

A vessel map goes straight to `extract`:

```python
import vascgraph

scan = vascgraph.sample("two-photon-map")
graph = vascgraph.extract(scan, margin=24)
print(graph)
```

```
VesselGraph(2832 nodes, 2837 edges, 90 junctions, 97 ends, 12 loops, 7 parts, length 5715 um)
```

`margin` is raised here because the widest vessel of this sample is about 18 voxels in radius.

A raw image is segmented first. `process` does all steps and saves the files:

<!-- needs weights -->
```python
result = vascgraph.process("mra.nii.gz", "results", segment="vesselfm")   # a file, or vascgraph.sample("mra")
result.graph, result.vessels, result.files
```

## Example scripts

The folder [`examples`](https://github.com/Damseh/VascularGraph/tree/master/examples) has scripts that run as they are. Change the
line with `scan` to use your own file.

| Script | Shows | Needs PyTorch |
|---|---|---|
| `1_vessel_map.py` | A vessel map to a graph: numbers, tables, files | no |
| `2_two_photon.py` | A raw two-photon stack, compared with vessels marked by hand | yes |
| `3_light_sheet.py` | A raw light-sheet block with a dense capillary network | yes |
| `4_mr_angiogram.py` | A raw MR angiogram of brain arteries | yes |
| `5_many_scans.py` | A folder of scans with one table of results | no |
| `6_in_your_pipeline.py` | Your own segmentation, and the graph in NetworkX, pandas, SciPy and ParaView | no |
| `7_whole_head.py` | A raw scan of a whole head, with a brain mask. Downloads the scan and takes about 3 minutes | yes |
| [`quick_start.ipynb`](https://github.com/Damseh/VascularGraph/blob/master/examples/quick_start.ipynb) | A notebook with pictures, which you can read on GitHub | no |
