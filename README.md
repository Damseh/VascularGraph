<h1 align="center">VascGraph</h1>

<p align="center"><b>VascGraph generates anatomical models of vascular maps from different image acquisitions.</b><br>
Give it a scan from a microscope or an MRI scanner. It finds the vessels, turns them into a graph with centrelines, radii and branch points, and builds a smooth 3D model. Set where blood enters and leaves, and you get a directed graph for blood flow simulation.</p>

<p align="center">
<a href="https://github.com/Damseh/VascularGraph/actions/workflows/tests.yml"><img alt="Automatic tests on Linux, Windows and Docker" src="https://github.com/Damseh/VascularGraph/actions/workflows/tests.yml/badge.svg?branch=master"></a>
<img alt="Python 3.10 to 3.14" src="https://img.shields.io/badge/python-3.10%20to%203.14-3776ab">
<img alt="Runs on Linux, macOS and Windows" src="https://img.shields.io/badge/runs%20on-Linux%20%7C%20macOS%20%7C%20Windows-555">
<a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-2ea44f"></a>
<a href="https://doi.org/10.1109/TMI.2020.3027500"><img alt="IEEE Transactions on Medical Imaging, 2020" src="https://img.shields.io/badge/paper-IEEE%20TMI%202020-b31b1b"></a>
</p>

<p align="center"><a href="https://damseh.github.io/VascularGraph/demo/"><img src="demo/images/hero.webp" width="100%" alt="A two-photon scan of the mouse brain becomes a vessel map, then a graph, then a 3D model"></a></p>

<p align="center"><b><a href="https://damseh.github.io/VascularGraph/demo/">Open the 3D demo</a></b> &nbsp;·&nbsp; <a href="docs/index.md">Documentation</a> &nbsp;·&nbsp; <a href="docs/install.md">Install</a> &nbsp;·&nbsp; <a href="docs/quick-start.md">Quick start</a> &nbsp;·&nbsp; <a href="docs/samples.md">Samples</a> &nbsp;·&nbsp; <a href="examples">Examples</a></p>

> [!NOTE]
> Version 1.0 is a full rewrite and an early release (alpha). The older version is on the [`original-version`](https://github.com/Damseh/VascularGraph/tree/original-version) branch.

## From scan to model

Every example starts from the image. The vessels were found by VascGraph's segmentation step, and no expert labels were used. Click a picture to turn and zoom the result in your browser.

### Two-photon microscopy: mouse cortex

<a href="https://damseh.github.io/VascularGraph/demo/?sample=two-photon"><img src="demo/images/two-photon.jpg" width="100%" alt="Two-photon example: raw scan, vessels found, graph and 3D model"></a>

A stack 0.5 mm wide and 0.1 mm deep: 389 vessels, 162 branch points, 15.8 mm in total. The authors of the dataset had already reduced the noise in this image.

A whole stack, 0.6 mm wide and 0.7 mm deep, from the brain surface down to the capillaries:

<a href="https://damseh.github.io/VascularGraph/demo/?sample=two-photon-deep"><img src="demo/images/two-photon-deep.jpg" width="100%" alt="Second two-photon example: raw scan, vessels found, graph and 3D model"></a>

It has 2,794 vessels, 1,576 branch points and 171 mm of vessel, 97% of it in one connected network. Some faint capillaries are missed, and so is a wide, dim vessel at one edge. <sub>Scan as in Gagnon et al. 2015 and Damseh et al. 2019 and 2021. Only pictures and the resulting model are shown here, and the scan is not included. <a href="demo/SOURCES.md">Sources</a>.</sub>

### MRI: deep veins of the human brain

<a href="https://damseh.github.io/VascularGraph/demo/?sample=mri"><img src="demo/images/mri.jpg" width="100%" alt="MRI example: raw scan, veins found, graph and 3D model"></a>

A T2*-weighted scan at 10.5 tesla, without contrast agent. The veins are the dark lines: 1,524 vessels, 754 branch points, 7.0 m in total. This is a slab 22 mm thick with only the veins 18 mm or more below the brain surface, and the uneven brightness was corrected first.

### MR angiography: brain arteries, without the skull

<a href="https://damseh.github.io/VascularGraph/demo/?sample=mra"><img src="demo/images/mask.webp" width="100%" alt="MR angiogram: the vessels of the whole head, then only those inside the brain mask, then the graph and the 3D model"></a>

In a scan of the whole head, vessels of the neck, scalp and face are found too (grey). Load a brain mask with the scan, and only the vessels of the brain are kept (red): 164 vessels, 65 branch points, 2.4 m in total.

```
vascgraph head.nii.gz graph.csv --segment vesselsim --mask brain.nii.gz --mask-grow 3
```

The mask can come from any brain extraction tool. The masks here were made with [SynthStrip](https://w3id.org/synthstrip). `--mask-grow 3` widens it by 3 mm, so that arteries on the surface of the brain stay in. [More about masks](docs/segmentation.md)

**Checked against an expert.** The same steps on a scan from the data used in the 2020 paper, compared afterwards with the vessel tree that came with it. This is one person's scan:

<p><img src="demo/images/kitware.jpg" width="100%" alt="Healthy volunteer seen from above: raw scan, graph without a mask, graph with a brain mask"></p>

| | Without mask | With mask |
|---|---|---|
| Expert vessel length found, within 1 mm | 27% | 47% |
| VascGraph vessel length that lies on an expert vessel, within 1 mm | 49% | 70% |

The mask helps a lot, but many thin vessels are still missed.

<sub>The MR brain images from healthy volunteers were collected and made available by the CASILab at The University of North Carolina at Chapel Hill and were distributed by the MIDAS Data Server at Kitware, Inc. <a href="https://marron.web.unc.edu/brain-artery-tree-data/">Data and terms</a>.</sub>

<sub>These are results as the program made them, and no expert has corrected them. Expect some missed, broken or false vessels, and look at your own results before you measure them. Scans, licences and exact steps are in <a href="demo/SOURCES.md">demo/SOURCES.md</a>.</sub>

## How it works

<a href="https://damseh.github.io/VascularGraph/demo/?sample=method"><img src="demo/images/method.webp" width="100%" alt="The method: a vessel map is filled with nodes, the nodes contract to the vessel middle, and radii are measured"></a>

1. **Vessel map.** Found in the scan by a published segmentation model, or loaded by you.
2. **Fill with nodes.** The vessels are filled with nodes, each linked to its neighbours.
3. **Contract.** Step by step, the nodes are pulled towards the vessel middle until only the centrelines are left.
4. **Measure and refine.** Centrelines are recentred, lost branches recovered, false ones removed, and the radius is measured at every node.

The moving dots above are the real contraction steps on a piece of the two-photon example. [More about the method](docs/method.md).

## Directed graphs for blood flow simulation

Set where blood enters (sources) and where it leaves (sinks), and every vessel gets a flow direction and a branching level. This is the whole way in the browser interface, from a raw scan to the saved file:

<a href="https://damseh.github.io/VascularGraph/demo/flow.mp4"><img src="demo/images/flow.webp" width="100%" alt="Video of the browser interface: a raw scan is opened, vessels are found, the graph is made, sources and sinks are suggested and changed, and the directed graph is coloured by branching level and saved. Then the same steps as commands"></a>

<sub>The step that finds the vessels took about 40 seconds and is sped up. Click the video to open it larger, with a pause button. Scan: brain arteries, MR angiography, CC0. <a href="demo/SOURCES.md">Sources</a>.</sub>

1. **Suggest.** VascGraph finds the open ends and suggests sources (white) and sinks (yellow) from the vessel widths, with a reason for each.
2. **Check and change.** You decide. Change any of them in the list or in the 3D view, and make the graph again.
3. **Save.** One file holds the graph with its directions, branching levels, sources and sinks.

**The same without the interface**, as commands:

```
vascgraph scan.nii.gz graph.npz --segment vesselsim --largest-part
vascgraph flow graph.npz directed.npz --suggest --vessels arteries   # suggests, lists and saves
vascgraph flow directed.npz directed.npz --source 36                 # changes node 36 to a source
vascgraph app directed.npz                                           # shows the result
```

or in Python, with a sample scan that comes with the package:

```python
import vascgraph

vessels = vascgraph.segment(vascgraph.sample("mra"), model="vesselsim")
graph = vascgraph.extract(vessels).largest_part()

found = vascgraph.suggest_openings(graph, "arteries")
sources = [end.node for end in found if end.role == "source"]
sinks = [end.node for end in found if end.role == "sink"]

flow = graph.directed(sources, sinks)
flow.save("directed.npz")                     # flow.levels, flow.sources, flow.sinks, ...
```

The suggestions are a start, not an anatomical finding, so check them. Where vessels form loops, the direction is an estimate from lengths and radii, and it is marked as one. The result is the input for a flow simulation, not the simulation itself. [More about blood flow direction](docs/flow.md)

**Repair the network first.** In the browser you can add and erase vessel voxels, slice by slice or in 3D, and add and remove segments of the graph. `vascgraph edit` and the Python functions do the same. [Change it by hand](docs/editing.md)

### Inside a two-photon stack, from the raw image to the flow

The whole way for one stack of a mouse brain: look at the raw image in 3D and slice by slice, find the vessels, explore the graph, pick the sources and sinks, make the directed graph, and then follow the flow from the surface down between the capillaries.

<a href="https://damseh.github.io/VascularGraph/demo/two-photon.mp4"><img src="demo/images/two-photon-film.webp" width="100%" alt="Video: a raw two-photon stack in 3D and in slices, the vessels found in it, the graph, the choice of sources and sinks, the directed graph, and then the camera travels along the flow inside the vessels"></a>

<sub>Click the video for the longer version, with a pause button. Finding the vessels and making the graph took about 24 minutes on 4 processor cores without a graphics card, and is sped up. Scan as in Gagnon et al. 2015 and Damseh et al. 2019 and 2021, not included and not for reuse. Vessels found with vesselFM, for research and non-commercial use only. <a href="demo/SOURCES.md">Sources</a>.</sub>

**Travel through the vessels yourself** in the [3D demo](https://damseh.github.io/VascularGraph/demo/?sample=two-photon-deep&stage=4): press "Travel inside", or drag to turn and scroll to zoom.

The sources and sinks here are an example. The shape of a vessel does not tell an artery from a vein, so the widest vessel tree was taken as the source. Capillaries form many loops, so nearly all directions inside the stack are estimates. For a real study, set the arteries and veins that you know.

## Start

**With Docker**, which sets up everything and opens in your browser:

```
git clone https://github.com/Damseh/VascularGraph.git
cd VascularGraph
docker compose up
```

**With pip**, to use it from Python (3.10 or newer, and a C++ compiler):

```
pip install "vascgraph[segment] @ git+https://github.com/Damseh/VascularGraph.git"
vascgraph check                         # tests the installation in a few seconds
vascgraph demo two-photon-map results   # a real vessel map to a graph
vascgraph demo two-photon results       # the same from the raw image; downloads a model once
vascgraph app                           # opens the interface in your browser
```

```python
import vascgraph

vessels = vascgraph.segment("scan.nii.gz")    # skip this if you already have a vessel map
graph = vascgraph.extract(vessels)
print(graph.summary())

graph.save("vessels.csv")                     # or .graphml, .json, .npz
graph.surface().save("vessels.glb")           # opens in PowerPoint and Blender
```

**Samples.** Small two-photon, light-sheet and MR angiography scans come with the package, for a quick try: [see them all](docs/samples.md), or start from the scripts and the notebook in [`examples`](examples).

**Only the main vessel tree.** `--largest-part`, `graph.largest_part()` or a checkbox in the browser keeps the largest connected part and leaves out the small pieces that are not connected to it.

**In your own pipeline.** One call goes from a scan, or a whole folder of scans, to saved files. You can plug in your own segmentation, and use the graph in NetworkX, pandas, SciPy and ParaView:

```python
result = vascgraph.process("scan.tif", "results", segment="vesselfm")
rows = vascgraph.process_folder("scans", "results", segment=lambda scan: scan.data > 80)
```

[Compilers, Windows and graphics cards](docs/install.md) · [Choosing a segmentation model](docs/segmentation.md) · [Settings and measurements](docs/graph.md) · [Output files](docs/files.md) · [Pipelines](docs/pipelines.md)

**It reads** NIfTI, DICOM, NRRD, MetaImage, TIFF, OME-Zarr, Imaris, Zeiss, Nikon, Leica, Olympus, HDF5, MATLAB, NumPy, Amira, Scanco, MINC, FreeSurfer, VTK and raw files. [Details for each format](docs/input.md).

## Tested

The badge at the top shows the latest automatic run on Linux, Windows and Docker. The [Mac tests](https://github.com/Damseh/VascularGraph/actions/workflows/mac.yml) run separately, because GitHub sometimes has no free Mac. The tests use vessels with a known answer and also cover unequal voxel spacing, every kind of input file, damaged files, the 3D surface and the browser interface.

| System | Python | Tested |
|---|---|---|
| Linux | 3.10, 3.14 | On every change |
| Linux | 3.11, 3.12, 3.13 | By hand, for 1.0.0a7 |
| macOS, Apple processor | 3.13 | On every change |
| Windows | 3.13 | On every change |
| Docker on Linux | 3.13 in the image | Builds and starts on every change. Raw image to graph tried by hand |

**Accuracy**, on 18 synthetic volumes with a known answer that were not used for tuning:

| Measure | Result |
|---|---|
| Distance to the true centreline | 0.28 voxel on average |
| Radius error | 3.0% on average |
| Branch points found | 648 of 666, with 4 false ones |

**Speed**, on 4 processor cores, from a vessel map to the graph:

| Volume | Time | Peak memory |
|---|---|---|
| 400 × 400 × 400, 5.4 million vessel voxels | 18 s | 0.24 GB |
| 800 × 800 × 800, 43 million vessel voxels | 2 min 24 s | 0.62 GB |

**Known limits**

- Whole-head CT does not work yet, because bone is taken for vessel.
- Finding vessels needs PyTorch, which has no current version for Macs with an Intel processor. Docker is the way there, but it has not been tried on a Mac.
- The two segmentation models are tested by hand on Linux, not in the automatic tests.
- NVIDIA graphics cards, and Docker on Mac and Windows, have not been tried.
- The accuracy above was measured on synthetic vessels. On real scans, only one angiogram has been compared with an expert's vessels so far, and about half of the vessel length was found.

## Licence and citation

The code is free under the [MIT licence](LICENSE). The segmentation models have their own terms: **vesselFM is for research and non-commercial use only, and that also covers the vessel maps and graphs made with it**, including the two-photon and MRI examples on this page. VesselSim (CC BY 4.0) has no such limit.

If VascGraph helps your work, please cite:

> R. Damseh, P. Delafontaine-Martel, P. Pouliot, F. Cheriet, F. Lesage. *Laplacian Flow Dynamics on Geometric Graphs for Anatomical Modeling of Cerebrovascular Networks.* IEEE Transactions on Medical Imaging, 2020. [doi:10.1109/TMI.2020.3027500](https://doi.org/10.1109/TMI.2020.3027500)

[BibTeX, and what to cite for the segmentation models](docs/cite.md)
