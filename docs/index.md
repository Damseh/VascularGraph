---
title: Home
nav_order: 1
permalink: /
---

# VascGraph

VascGraph turns a 3D image of blood vessels into a graph: the centreline of every vessel, its radius, the points where
vessels branch, and the links between them. You can measure the graph, look at it in 3D, and take it to other programs.

![Vessel graph with smooth walls, coloured by radius](images/graph-walls.jpg)

## What it does

1. **Opens your scan.** It reads the common [microscopy and medical formats](input.md), with their voxel size.
2. **Finds the vessels.** A raw image goes through a published [deep learning model](segmentation.md). Skip this step if your
   volume is already segmented.
3. **Makes the graph.** The [method](method.md) runs in C++ on all processor cores, block by block, so a volume can be larger
   than the memory.
4. **Measures and saves.** You get [lengths, radii and branch points](measuring.md), [tables and graph files](files.md), and
   [smooth 3D surfaces](surfaces.md).

## Where to start

| You want to | Read |
|---|---|
| Install it | [Install](install.md) |
| See a first result in a few minutes | [Quick start](quick-start.md) |
| Test it on real scans that come with it | [Samples and quick test](samples.md) |
| Work with the mouse, without writing code | [Browser interface](browser.md) |
| Use it in your own code or pipeline | [Use it in your code](pipelines.md) |
| Look up a function or an option | [Python reference](python.md), [Command line](command-line.md) |
| Solve a problem | [Problems and answers](problems.md) |

VascGraph 1.0 is an early version (alpha) of a full rewrite. If you used the first version, see
[Coming from the first version](first-version.md).
