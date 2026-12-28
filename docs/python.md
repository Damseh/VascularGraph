---
title: Python
parent: Reference
nav_order: 1
---

<!-- Made by docs/make_reference.py from the docstrings. Change those, not this file. -->

# Python

Everything here is in the package itself: `import vascgraph`, then `vascgraph.extract(...)`. The [guides](guides.md) show how the
parts work together.

- **Read and write volumes:** [`read_volume`](#read_volume), [`Volume`](#volume), [`save_volume`](#save_volume), [`supported_formats`](#supported_formats), [`ChoiceNeeded`](#choiceneeded)
- **All steps in one call:** [`process`](#process), [`process_folder`](#process_folder), [`Result`](#result)
- **Find the vessels:** [`segment`](#segment), [`MODELS`](#models), [`download_weights`](#download_weights), [`read_mask`](#read_mask), [`apply_mask`](#apply_mask)
- **Change them by hand:** [`paint`](#paint), [`remove_piece`](#remove_piece), [`edit`](#edit)
- **Make the graph:** [`extract`](#extract), [`Settings`](#settings)
- **The graph:** [`VesselGraph`](#vesselgraph), [`load`](#load), [`compare`](#compare), [`diadem`](#diadem)
- **Blood flow:** [`suggest_openings`](#suggest_openings), [`Opening`](#opening), [`ask_ai`](#ask_ai), [`Proposal`](#proposal), [`DirectedGraph`](#directedgraph)
- **Surfaces:** [`SurfaceMesh`](#surfacemesh)
- **The browser interface:** [`view`](#view)
- **Try it out:** [`check`](#check), [`sample`](#sample), [`sample_mask`](#sample_mask), [`SAMPLES`](#samples), [`synthetic_vessels`](#synthetic_vessels)

## read_volume

```python
read_volume(path, shape=None, dtype='uint8', *, channel=None, time=None, image=None, level=0)
```

Open a volume and read its voxel spacing.

| Parameter | Meaning |
|---|---|
| `path` | A file, a ZIP file, or a folder that holds DICOM files, an OME-Zarr volume or one image per slice. |
| `shape`, `dtype` | Size as x, y, z and voxel type of a `.raw` file, which carries no header. |
| `channel`, `time`, `image` | Which one to read, as a number from 0 or a name, when the file holds several. Without a choice, `ChoiceNeeded` is raised and lists them. `time="z"` reads a time series as a stack of slices. |
| `level` | 0 is the full size. OME-Zarr and Imaris files also hold smaller copies: 1, 2 and so on. |

## Volume

```python
Volume(data, spacing=None, unit='voxel', name='array')
```

A 3D volume with axes z, y, x (slices first).

`spacing` is the voxel size along x, y, z, or None when it is not known.

## save_volume

```python
save_volume(volume, path)
```

Write a volume, such as a segmentation, as `.nii` or `.nii.gz`, to check it in an image viewer.

## supported_formats

```python
supported_formats()
```

File endings that `read_volume` accepts. It also accepts folders of slices, DICOM and OME-Zarr.

## ChoiceNeeded

```python
ChoiceNeeded(name, option, choices)
```

The file holds several channels, time points or images, and one must be chosen.

`option` is the argument of `read_volume` to use, and `choices` are the names to choose from.

## process

```python
process(
    volume,
    folder=None,
    *,
    name=None,
    segment=None,
    spacing=None,
    unit=None,
    largest_part=False,
    node_spacing=None,
    save=('npz', 'csv', 'vessels', 'map'),
    read_options=None,
    segment_options=None,
    extract_options=None,
    progress=None,
)
```

Read a scan, find its vessels when it is a raw image, make the graph and save the results.

| Parameter | Meaning |
|---|---|
| `volume` | A path, a `Volume`, or an array with axes z, y, x. |
| `folder` | Where the files go. It is made when it does not exist. Without it nothing is saved. |
| `name` | Start of the file names. Default: the name of the scan. |
| `segment` | None when `volume` is a vessel map already. For a raw image, the name of a model (see `vascgraph.MODELS`) or your own function: it gets the `Volume` and returns the vessel map, as an array of the same shape or as a `Volume`. |
| `spacing`, `unit` | Voxel size along x, y, z and its unit. They replace what the file says. |
| `largest_part` | Keep only the largest connected part of the graph, as `VesselGraph.largest_part` does. This comes before `node_spacing`. |
| `node_spacing` | Put the nodes at equal distances along each vessel, this many voxels apart. |
| `save` | Files to write: `"npz"`, `"json"`, `"csv"` (nodes and edges), `"vessels"` (a table with a row for each vessel), `"graphml"`, `"vtp"`, `"swc"`, `"glb"`, `"ply"`, `"stl"` (smooth walls), and `"map"` (the vessel map, when this call made it). |
| `read_options`, `segment_options`, `extract_options` | More settings for `read_volume`, for the model in `segment` and for `extract`, as dicts. |
| `progress` | Called as `progress(stage, done, total)`. An error raised in it stops the run. |

## process_folder

```python
process_folder(
    scans,
    folder,
    *,
    overwrite=False,
    save=('npz', 'csv', 'vessels', 'map'),
    report=None,
    **options,
)
```

Run `process` on many scans and write `summary.csv`, with one row for each.

A scan that fails does not stop the others: its row holds the error. A scan that was finished before, with the
same settings and unchanged since, is not run again, so a stopped run can be started again.

| Parameter | Meaning |
|---|---|
| `scans` | A folder, in which every file of a supported type and every subfolder is one scan, or a list of paths. For the slices of a single scan in a folder, use a list with that folder. |
| `folder` | Where the files go. |
| `overwrite` | Run finished scans again. |
| `save` | As in `process`. The `.npz` is always written. |
| `report` | Called with the row of each scan when it is finished. |
| `options` | The other settings of `process`, the same for all scans. |

**Returns:** The rows of `summary.csv` as dicts: `scan`, `name`, `status` (`"done"`, `"done before"` or
`"failed"`), `error`, `seconds` and the numbers of `VesselGraph.summary`. With `largest_part`, `parts_before`
and `length_share` say how many parts there were and which share of the vessel length was kept.

## Result

```python
Result(volume, vessels, graph, files=..., seconds=0.0)
```

What `process` made.

| Property | Meaning |
|---|---|
| `volume` | The scan as it was read |
| `vessels` | The vessel map, or the scan itself when it was one already |
| `graph` | The `VesselGraph` |
| `files` | Paths of the saved files |
| `seconds` | The run time |

## segment

```python
segment(
    volume,
    *,
    mask=None,
    mask_grow=0,
    model='vesselfm',
    spacing=None,
    unit=None,
    vessels='bright',
    threshold=0.5,
    scales=(1.0,),
    grid=None,
    clip=None,
    overlap=0.25,
    min_size=200,
    device=None,
    weights=None,
    progress=None,
)
```

Find the vessels in a raw volume. The result goes straight into `extract`.

| Parameter | Meaning |
|---|---|
| `volume`, `spacing`, `unit` | As in `extract`, but with image brightness instead of a vessel map. |
| `mask`, `mask_grow` | Keep only the vessels inside this mask, for example a brain mask that leaves out skull and scalp. It has the same voxels as the volume, and values above 0 are inside. `mask_grow` moves its border outwards by a distance in the unit of the spacing. The brightness limits come from the inside only, and blocks outside are skipped. See `read_mask`. |
| `model` | `"vesselfm"` or `"vesselsim"`. See `vascgraph.MODELS` for their licences. |
| `vessels` | `"bright"` or `"dark"`: whether vessels are brighter or darker than their surroundings. |
| `threshold` | Vessel probability, between 0 and 1, above which a voxel counts as vessel. Lower finds more vessels. |
| `scales` | Resolutions to run at and average. `(1, 0.5)` helps when vessels are many voxels wide. |
| `grid` | Side of the cubic voxels that the model sees, in the unit of the spacing. Default: the finest spacing. |
| `clip` | Percentiles of the brightness that become 0 and 1. Default: (1, 99.9) for vesselFM, which did better than its authors' (1, 99) when vessels fill little of the volume, and (1, 99) for VesselSim. |
| `overlap` | Overlap of neighbouring blocks, from 0 to below 1. More is slower and a little smoother. |
| `min_size` | Separate pieces with fewer voxels than this are removed. 0 keeps everything. |
| `device` | `"cuda"`, `"mps"` or `"cpu"`. Default: a graphics card when PyTorch finds one. |
| `weights` | Path to a weights file that you downloaded yourself. |

## MODELS

The segmentation models, by name. Each one has `title`, `licence`, `citation`, `url` and `megabytes`.

| Name | Model | Download | Licence |
|---|---|---|---|
| `vesselfm` | vesselFM | 126 MB | research and non-commercial use only, which also covers the segmentations it makes; https://huggingface.co/bwittmann/vesselFM/blob/main/LICENSE |
| `vesselsim` | VesselSim | 522 MB | CC BY 4.0; https://huggingface.co/e-rain/VesselSim |

## download_weights

```python
download_weights(model='vesselfm', progress=None)
```

Download the weights of a model, unless they are in the cache, and return their path.

## read_mask

```python
read_mask(mask, volume, *, grow=0, spacing=None)
```

The part of `volume` that a mask keeps, as an array of true and false with the axes z, y, x.

| Parameter | Meaning |
|---|---|
| `mask` | A path, a `Volume` or an array with the same voxels as `volume`. Values above 0 are inside, so a mask, a map with labels and a scan whose skull was already removed all work. |
| `grow` | Move the border of the mask outwards by this distance, in the unit of the spacing. Vessels on the surface of the brain and at its base lie at the very border of a tight mask. |
| `spacing` | As in `extract`. Only `grow` uses it. |

## apply_mask

```python
apply_mask(volume, mask, *, grow=0)
```

A copy of a volume in which everything outside a mask has the lowest value, for viewing and saving.

To find vessels, give the mask to `segment` instead: the border that is cut here can look like a vessel.
`mask` and `grow` are described at `read_mask`.

## paint

```python
paint(vessels, points, radius, *, erase=False, flat=None)
```

Add voxels to a vessel map with a round brush, or take them away. Returns a new map of 0 and 1.

| Parameter | Meaning |
|---|---|
| `vessels` | A path, a `Volume` or an array. Voxels above 0 are vessel. |
| `points` | One place x, y, z, or several that the brush passes in a straight line from one to the next. They count from the centre of the first voxel, in the unit of the voxel size, like `graph.positions`. |
| `radius` | Of the brush, in the same unit. The voxels nearest to the line are always changed. |
| `erase` | Take the voxels away. |
| `flat` | `"x"`, `"y"` or `"z"` changes only the slice across this axis that is nearest to each point. |

## remove_piece

```python
remove_piece(vessels, point)
```

A copy of a vessel map without the connected piece at `point`, a place x, y, z as in `paint`.

## edit

```python
edit(target, edits)
```

Make saved changes again, on a vessel map or on a graph. The original stays as it is.

| Parameter | Meaning |
|---|---|
| `target` | A `VesselGraph`, or a vessel map as a path, a `Volume` or an array. |
| `edits` | A list of changes, or a `.json` file or dict that holds one as `"map"` or `"graph"`. The browser interface saves such a file, and `graph.info["edits"]` holds the changes that were made to a graph. |

## extract

```python
extract(
    volume,
    *,
    mask=None,
    mask_grow=0,
    spacing=None,
    unit=None,
    threshold=0,
    grid=None,
    accuracy=True,
    block=100,
    margin=16,
    threads=None,
    settings=None,
    progress=None,
)
```

Build the graph of a segmented vessel volume.

| Parameter | Meaning |
|---|---|
| `volume` | A file path, a `Volume`, or a 3D NumPy array with axes z, y, x (slices first). For an array with axes x, y, z, such as nibabel returns, pass `array.transpose()`. |
| `spacing` | Voxel size along x, y, z. Replaces the spacing in the file. Without either, voxels are cubes of side 1. |
| `unit` | Name of the length unit, for the output. |
| `mask`, `mask_grow` | Keep only what is inside this mask, as in `segment`. Not needed when `segment` had the mask already. |
| `threshold` | Voxels above this value are vessel. |
| `grid` | Side of the cubic working voxels, in the unit of the spacing. Default: the finest spacing. |
| `accuracy` | Measure radii on the vessel section, recover lost branches, remove false ones and place branch points. |
| `block`, `margin` | Size of the blocks that are held in memory, and the overlap around them, in working voxels. Smaller blocks need less memory. The margin should be at least the largest vessel radius. |
| `threads` | Processor threads. Default: all of them. |
| `progress` | Called as `progress(stage, done, total)`. An error raised in it stops the run. |

## Settings

```python
Settings(
    speed=0.05,
    distance=0.5,
    medial=0.5,
    angle=10.0,
    stop=0.002,
    free_steps=3,
    polygon_area=50.0,
    polygon_size=10,
)
```

Settings of the contraction. The defaults fit most volumes; lengths count working voxels.

| Setting | Default | Meaning |
|---|---|---|
| `speed` | 0.05 | How strongly a node is held in place in each step |
| `distance` | 0.5 | Weight of the neighbours by distance |
| `medial` | 0.5 | Weight of the neighbours by radius, which pulls towards the vessel middle |
| `angle` | 10 | A node is on the centreline when its links are this straight, in degrees |
| `stop` | 0.002 | Contraction ends when the area of small loops, per vessel voxel, is below this |
| `free_steps` | 3 | Steps taken before the stop rule is checked |
| `polygon_area` | 50 | Loops with a smaller area than this are closed |
| `polygon_size` | 10 | Loops with fewer nodes than this may be closed |

## VesselGraph

```python
VesselGraph(positions, radii, edges, unit='voxel', info=...)
```

A graph of vessel centrelines.

`positions` holds x, y, z for each node, from the centre of the first voxel, `radii` the vessel radius
at each node, and `edges` pairs of node numbers. All lengths are in `unit`.

| Property | Meaning |
|---|---|
| `n_nodes` | Number of nodes |
| `n_edges` | Number of edges |
| `sources` | Numbers of the nodes where blood enters, set by `directed` or in `info["sources"]`. |
| `sinks` | Numbers of the nodes where blood leaves, set by `directed` or in `info["sinks"]`. |
| `degrees` | Number of links at each node. |
| `junctions` | Numbers of the nodes where vessels branch. Side branches that leave within about half a vessel radius of each other count as one. |
| `ends` | Numbers of the nodes where a vessel ends. |
| `edge_lengths` | Length of each edge |
| `total_length` | Length of all vessels together |
| `parts` | Number of the connected part that each node belongs to. |
| `n_parts` | Number of connected parts |
| `n_loops` | Number of independent loops. |
| `voxel` | Side of the finest voxel of the volume behind this graph, or None when it is not known. |

### VesselGraph.vessels

```python
vessels()
```

Split the graph at its junctions and ends.

Each vessel is a dict with `nodes` (node numbers in order), `length`, `mean_radius`, `volume`
and `tortuosity` (length over the straight distance; infinite for a closed loop).

### VesselGraph.largest_part

```python
largest_part()
```

A new graph with only the largest connected part. This graph stays as it is.

The largest part is the one with the greatest total vessel length. The small pieces that are not connected to
it are left out. `info["largest_part"]` of the new graph says how many `parts` there were and which share
of the vessel length was kept, as `length_share`.

### VesselGraph.resample

```python
resample(spacing=1.0, *, voxels=True)
```

A new graph with nodes at equal distances along each vessel. This graph stays as it is.

Junctions, vessel ends, sources and sinks keep their places. The nodes between them are set on the same centreline, with
the radius found there. A vessel must hold a whole number of steps, so its step is the nearest one to
`spacing` that fits. A vessel shorter than `spacing` becomes one link.

| Parameter | Meaning |
|---|---|
| `spacing` | Distance between nodes, such as 0.5, 1 or 2. |
| `voxels` | `spacing` counts sides of the finest voxel. Otherwise it is a length in `unit`. |

### VesselGraph.directed

```python
directed(sources=None, sinks=None, *, levels_from=None, notes=None)
```

A new graph in which every edge points the way the blood flows, with branching levels.

Returns a `DirectedGraph` with the same nodes. This graph stays as it is.
`suggest_openings` helps to find the sources and sinks.

With sinks, the directions come from a pressure that is 1 at every source and 0 at every sink, in vessels with
the resistance of their radii and lengths (Poiseuille). Networks with loops, such as capillaries, need this.
Without sinks, blood runs away from the nearest source, which is right for a tree such as arteries in an MR
angiogram. With sinks alone, blood runs to the nearest one, for veins, and the levels count from there.

| Parameter | Meaning |
|---|---|
| `sources` | Numbers of the nodes where blood enters. Default: those in `info["sources"]`. |
| `sinks` | Numbers of the nodes where blood leaves. Default: those in `info["sinks"]`. |
| `levels_from` | `"sources"`, or `"sinks"` to count the branching levels from the trunk of a vein. Default: the sources, when there are any. |
| `notes` | Why these places were chosen, to save with the graph: a list of dicts with `node`, `reason` and `confidence` ("high", "medium", "low" or None). Default: those in `info["openings"]`. |

### VesselGraph.add_vessel

```python
add_vessel(points, radius=None, *, follow=None, dark=False)
```

A new graph with one more vessel. This graph stays as it is, and its nodes keep their numbers.

A `DirectedGraph` gets its directions again. When a source or sink sits at the end of a vessel that is
made longer, it moves to the new open end. `info["edits"]` lists the changes, for `edit`.

| Parameter | Meaning |
|---|---|
| `points` | The way of the vessel, with at least two points. The first and the last can be the number of a node, which the vessel then joins. All others are places x, y, z, like `positions`. |
| `radius` | The vessel radius, in `unit`. Default: measured in `follow` when that is a vessel map. Otherwise taken from the vessels whose ends it joins. |
| `follow` | A raw image or vessel map with the same origin as the graph, as a path or a `Volume`. The vessel then follows the brightest way between the points, or the middle of the mapped vessel. Without it, the way is straight from point to point. |
| `dark` | Vessels in `follow` are darker than their surroundings. |

### VesselGraph.remove_vessels

```python
remove_vessels(places)
```

A new graph without some vessels. This graph stays as it is.

A vessel runs from one branch point or end to the next, and all of it is removed. The nodes that remain get new numbers,
without gaps. A `DirectedGraph` gets its directions again.

| Parameter | Meaning |
|---|---|
| `places` | One vessel, or a list of several. A vessel is named by the number of a node inside it or at its open end, by a tuple of two linked nodes, or by a tuple x, y, z, a place that stands for the vessel nearest to it. |

### VesselGraph.smooth

```python
smooth(amount=1.0)
```

A new graph with the same nodes and links on a smooth centreline with smooth radii.

This is the line that the browser interface draws. Junctions and radii move a little, so measure on the
graph itself. `amount` sets how smooth it is: 0 changes nothing and 2 is twice as smooth as 1.

### VesselGraph.surface

```python
surface(*, smooth=1.0, fillet=0.8, detail=0.6)
```

The vessel walls as one closed triangle mesh, for 3D programs, printing and simulation.

Returns a `SurfaceMesh`. `smooth` is the amount for `smooth`, `fillet` rounds
the corners where vessels branch, as a share of the vessel radius, and `detail` is the side of
the triangles as a share of the vessel radius: a smaller one gives more triangles, and above 1.1 nothing
changes. Vessels that pass close by without a branch point stay separate.

### VesselGraph.summary

```python
summary()
```

The main numbers of the graph.

### VesselGraph.to_networkx

```python
to_networkx()
```

The graph as a networkx.Graph with x, y, z and radius on nodes and length on edges.

A `DirectedGraph` becomes a networkx.DiGraph, with its levels and flow on the edges too.

### VesselGraph.from_networkx

```python
from_networkx(g, unit=None)
```

A graph from a networkx one, such as `to_networkx` or the first VascGraph makes.

Each node needs `x`, `y` and `z`, or `pos` with the three. Its radius is `radius` or `r`, and 0
without either. `unit` replaces the `unit` of the networkx graph. Nodes with the `role` "source" or
"sink" keep it, so that `directed` finds them.

### VesselGraph.to_pandas

```python
to_pandas()
```

Three pandas tables: nodes, edges, and vessels between branch points. Needs pandas.

The column `vessel` of the edges is the row of the vessel table. The tables of a
`DirectedGraph` also have the levels and the flow, and its edges go `from` a node `to`
the next.

### VesselGraph.to_scipy

```python
to_scipy()
```

The links as a SciPy sparse matrix of lengths, for `scipy.sparse.csgraph` and similar.

It is symmetric. That of a `DirectedGraph` goes from the row to the column only.

### VesselGraph.save

```python
save(path)
```

Write the graph. The ending sets the format, and the files written are returned.

- `.npz`: everything, for reading back with `load`
- `.csv`: two tables, NAME_nodes.csv and NAME_edges.csv
- `.json`: nodes and edges as lists
- `.graphml`: for Gephi, Cytoscape and similar programs (needs networkx)
- `.vtp`: for ParaView and VTK: a line for each vessel, with the radius at each point
- `.swc`: for programs that work on trees, in micrometres. Loops are opened, with a warning

The files of a `DirectedGraph` also hold the directions, levels, flow, sources and sinks.
An .swc file starts at the source and has no place for the rest.

## load

```python
load(path)
```

Read a graph written by `VesselGraph.save` as `.npz` or `.json`, or a tree from an `.swc` file.

Other programs write `.swc` too. Its lengths are taken as micrometres, unless VascGraph wrote another unit.
A `DirectedGraph` comes back as one, except from `.swc`.

## compare

```python
compare(graph, truth, *, tolerance=None)
```

Compare a graph with a known one of the same volume, such as one made from a hand-drawn vessel map.

The result has the measures of the VascGraph paper (IEEE TMI 2021) next to simple shares. All are taken along
the centrelines, so the number and the spacing of the nodes do not matter.

| Parameter | Meaning |
|---|---|
| `tolerance` | Largest distance, in the unit of the graphs, at which two places count as the same. It is also the sigma of NetMets. Default: the vessel radius in `truth` at that place, and at least 2 voxels. |

**Returns:** A dict. All shares are between 0 and 1.

- `precision`: share of the length of `graph` that lies on a vessel of `truth`
- `recall`: share of the length of `truth` that `graph` found
- `f1`: the two in one number
- `distance`: mean distance between the centrelines, where they agree
- `radius_error`: mean difference of the radii there, as a share of the true radius (nan without radii)
- `radius_rmse`: root mean square difference of the radii there, in the unit of the graphs
- `junction_precision`: share of the branch points of `graph` that are in `truth`
- `junction_recall`: share of the branch points of `truth` that `graph` found
- `gfnr`: geometric false negative rate: how far `truth` is from `graph`, 0 is best
- `gfpr`: geometric false positive rate: how far `graph` is from `truth`, 0 is best
- `cfnr`: share of the vessels of `truth` whose connection is missing in `graph`
- `cfpr`: share of the vessels of `graph` whose connection is not in `truth`

The last four are those of NetMets (Mayerich et al. 2012). `radius_error` is the mean absolute percentage
error of the paper, as a share.

## diadem

```python
diadem(graph, truth, *, root=None, tolerance=None, program=None)
```

The DIADEM score of a vessel tree against a known one: 1 is the best, 0 the worst.

It asks for each branch point and end of `truth` whether `graph` has it at the same place and at the same
path length from its ancestors. Points with more vessels behind them count more.

The score is for trees. Of each graph, only the connected part at `root` counts, and its loops are opened
with a minimum spanning tree, as in the VascGraph paper. A warning tells when that leaves anything out. Use
`compare` for networks with loops.

It is computed by the original program of Gillette et al. (2011), which needs Java and is not part of this
package. `DiademMetric.jar` and `JSAP-2.1.jar` are in `legacy/VascGraph/GraphValidation` of the VascGraph
repository. Keep both in one folder.

| Parameter | Meaning |
|---|---|
| `root` | x, y, z of the place where the tree starts, in the unit of the graphs. Default: the thickest vessel end of `truth`. |
| `tolerance` | Largest distance, in the unit of the graphs, at which two points count as the same. Default: the mean vessel radius of `truth`, and at least 2 voxels. |
| `program` | Path of `DiademMetric.jar`. Default: the environment variable `VASCGRAPH_DIADEM`. |

## suggest_openings

```python
suggest_openings(graph, vessels='both')
```

Vessel ends that are likely sources and sinks, the widest first. Check them before you use them.

The rules look at the radius near each vessel end, at whether the scan cuts the vessel off, and at which ends are
joined by wide vessels. They run on this computer and use the graph alone, not the image.

>>> found = vascgraph.suggest_openings(graph, "arteries")
>>> sources = [o.node for o in found if o.role == "source"]
>>> sinks = [o.node for o in found if o.role == "sink"]
>>> flow = graph.directed(sources, sinks)

| Parameter | Meaning |
|---|---|
| `graph` | The vessel graph. Its `VesselGraph.largest_part` is often the better choice. |
| `vessels` | What the scan shows. `"arteries"`, as in MR or CT angiography: the wide ends are sources and the others are sinks. `"veins"`, as in venography: the other way round. `"both"`, as in microscopy with capillaries: only the wide ends are listed, with the role None, because the shape does not tell an artery from a vein. |

**Returns:** A list of `Opening`, each with `node`, `role`, `confidence`, `reason`, `radius`, `position`,
`at_border` and `tree`.

## Opening

```python
Opening(node, role, confidence, reason, radius, position, at_border, tree)
```

A vessel end where blood may enter or leave, as `suggest_openings` gives it.

## ask_ai

```python
ask_ai(graph, vessels='both', about='', key=None, progress=None)
```

Ask an AI model for the likely sources and sinks. Check its proposal before you use it.

This sends positions, radii and lengths of vessels, and what you write in `about`, to Anthropic. It does not send
the image or the name of the file. It needs your own API key, and each request is paid from your account. It also
needs one more package: `pip install "anthropic>=2.2"`.

>>> found = vascgraph.ask_ai(graph, "both", "mouse cortex, z = 0 is the brain surface")
>>> print(found.summary)
>>> flow = graph.directed(found.sources, found.sinks, notes=found.notes)

| Parameter | Meaning |
|---|---|
| `graph` | The vessel graph. |
| `vessels` | What the scan shows: `"arteries"`, `"veins"` or `"both"`. |
| `about` | What you know about the scan: organ, species, method, and which way x, y and z point. |
| `key` | The API key. Default: the one in the environment variable `ANTHROPIC_API_KEY`. |
| `progress` | Called with the number of each step. |

## Proposal

```python
Proposal(sources, sinks, notes, summary, tokens)
```

Sources and sinks that an AI model proposes, as `ask_ai` gives them.

## DirectedGraph

```python
DirectedGraph(
    positions,
    radii,
    edges,
    unit='voxel',
    info=...,
    levels=None,
    carries=None,
    certain=None,
    flow=None,
    pressure=None,
)
```

A graph in which every edge points the way the blood flows. `VesselGraph.directed` makes it.

It holds the same nodes as the graph it was made from, and each row of `edges` goes from the upstream node to the
downstream node. For each edge there is also:

- `levels`: the branching level: 1 for a vessel that leaves a source, and one more after each branch point.
              0 where no source is connected. `info["levels_from"]` tells when they count from the sinks
- `carries`: False in a dead end, where no blood can flow because no path from a source to a sink goes through it
- `certain`: True where the sources and sinks alone fix the direction. In a loop it also depends on the radii,
              or without sinks on the distances, so there it is an estimate
- `flow`: share of all the blood that takes this edge, from 0 to 1, or None without sinks

`pressure` holds a number for each node, 1 at the sources and 0 at the sinks, or None without sinks.
Flow and pressure come from a simple model that sets the directions. They do not replace a simulation.

`info["openings"]` holds why each source and sink was chosen, when that was noted: a
list of dicts with `node`, `role`, `reason` and `confidence`. All of this is kept by `save`.

| Property | Meaning |
|---|---|
| `node_levels` | The branching level at each node: the smallest of its vessels, and 0 where no source is connected. |

### DirectedGraph.summary

```python
summary()
```

The main numbers of the graph, with shares of the vessel length.

### DirectedGraph.without_dead_ends

```python
without_dead_ends()
```

A new graph with only the vessels that carry blood from a source to a sink, for a simulation.

It has no direction yet: call `directed` on it. It needs sinks, because without them every
vessel end counts as a place where blood leaves.

## SurfaceMesh

```python
SurfaceMesh(points, normals, triangles, radii, vessel, unit='voxel')
```

A closed triangle mesh that does not cross itself, see `check`.

Every point has a normal, the vessel radius and the number of its vessel.

| Property | Meaning |
|---|---|
| `volume` | Volume inside the mesh |
| `area` | Area of the mesh |

### SurfaceMesh.check

```python
check()
```

Whether a simulation or a 3D printer can use the mesh.

`ok` is True when all of these are 0: `open_edges`, edges that do not have exactly two triangles, with
opposite directions; `crossings`, triangles that pass through each other; and `empty`, triangles without area.
`parts` and `loops` count the separate pieces of the surface and the loops that the vessels form. They can differ
a little from those of the graph, for example because a loop smaller than the vessels around it closes up.

### SurfaceMesh.colours

```python
colours()
```

Red, green and blue of each point, by radius.

### SurfaceMesh.save

```python
save(path)
```

Write the mesh. The ending sets the format.

- `.glb`: with colours, for PowerPoint, Blender and web pages
- `.ply`: with colours, radius and vessel number, for ParaView, MeshLab and Python
- `.stl`: the shape alone, for 3D printing and simulation

## view

```python
view(volume=None, graph=None, *, mask=None, mask_grow=0, port=0, browser=True, host='127.0.0.1')
```

Open the browser interface, with a volume, a graph or both when they are given.

| Parameter | Meaning |
|---|---|
| `volume` | A path, a `Volume` or a NumPy array with axes z, y, x. |
| `graph` | A `VesselGraph`, or the path of a saved one. |
| `mask`, `mask_grow` | Keep only what is inside this mask, as in `segment`. |
| `port` | Port of the local server. 0 takes a free one. |
| `browser` | Open the page in the default web browser. Otherwise open `address` yourself. |
| `host` | Network address to listen on. Change it only inside a container, where `"0.0.0.0"` lets the port be published to the computer that runs the container. |

It returns a window, with these:

| Property | Meaning |
|---|---|
| `graph` | The graph made or opened in the browser, or None. |
| `vessels` | A copy of the vessel map as a Volume, with the changes made in the browser, or None. It exists once the browser has found the vessels in a raw image, or once you started to change a map there. |

### Window.show

```python
show(volume=None, graph=None, mask=None, mask_grow=0)
```

Show another volume, another graph, or both. With a mask, only what is inside it is kept.

### Window.close

```python
close()
```

Stop the interface and delete its temporary files.

## check

```python
check(segment=False, model='vesselfm', *, quiet=False)
```

Try each part of VascGraph on small data with a known answer, and say what works.

It takes a few seconds and downloads nothing. `segment=True` also finds the vessels in a raw scan with
`model`, which downloads its weights on first use and can take a minute without a graphics card.

Returns True when everything that was tried works. Without PyTorch, only segmentation is missing: that is
said, and does not count as a failure unless `segment=True`.

## sample

```python
sample(name='two-photon', progress=None)
```

One of the sample scans, as a `Volume`. `vascgraph.SAMPLES` lists them.

A raw one goes to `segment` first. `"two-photon-map"` goes straight to `extract`.

## sample_mask

```python
sample_mask(name)
```

A brain mask for a sample of a whole head, for `segment(..., mask=...)`. None for the other samples.

For `"mra-head"` it follows the brain. For `"mra-kitware"` it is an ellipsoid of about the size of the brain,
so a little of the scalp can stay and a few vessels at the border can be missing.

## SAMPLES

The sample scans, by name. Each one has `title`, `raw` (True for an image that must be segmented), `source`, `licence`, and `segment_options` and `extract_options`, the settings of `segment` and `extract` that suit it. [Samples and quick test](samples.md) describes them: `two-photon`, `two-photon-map`, `light-sheet`, `mra`, `mra-head`, `mra-kitware`.

## synthetic_vessels

```python
synthetic_vessels(size=96, spacing=(1.0, 1.0, 1.0))
```

A small vessel tree with four junctions, one loop and radii from 3 to 6.

Returns the vessel map (axes z, y, x) and the true graph. `size` is the side of the cube in units of length;
`spacing` is the voxel size along x, y, z.
