---
title: Command line
parent: Reference
nav_order: 2
---

# Command line

```
vascgraph VOLUME GRAPH [options]
```

`VOLUME` is a file or a folder of any [supported type](input.md). `GRAPH` is the file to write, and its ending sets the format:
`.csv`, `.npz`, `.json`, `.graphml`, `.vtp` or `.swc`. See [Output files](files.md).

```
vascgraph vessels.nii.gz graph.csv
vascgraph stack.tif graph.graphml --spacing 0.5,0.5,2 --unit um
vascgraph big.raw graph.npz --size 2000,2000,1000 --dtype uint8
vascgraph raw.nii.gz graph.csv --segment vesselfm --save-vessels vessels.nii.gz
vascgraph vessels.nii.gz graph.csv --node-spacing 1 --surface vessels.glb
```

## Reading the volume

| Option | Meaning |
|---|---|
| `--spacing X,Y,Z` | Voxel size. Replaces the one in the file |
| `--unit UNIT` | Name of the length unit, such as `um` |
| `--channel`, `--image` | Which one to read, as a number from 0 or a name |
| `--time` | Time point to read, or `z` if the time points are really slices |
| `--level N` | Read a smaller copy (OME-Zarr, Imaris) |
| `--size X,Y,Z`, `--dtype TYPE` | Size and voxel type of a `.raw` file. The type is `uint8` unless you change it |
| `--mask FILE` | Keep only what is inside this mask, such as a brain mask. It has the same voxels as the volume |
| `--mask-grow N` | Move the border of the mask outwards by N, in the unit of the voxel size |

## Raw images

These need the `segment` extra. See [Find the vessels](segmentation.md).

| Option | Meaning |
|---|---|
| `--segment MODEL` | The input is a raw image. Find the vessels with `vesselfm` or `vesselsim` |
| `--dark` | Vessels are darker than their surroundings |
| `--probability P` | Lower finds more vessels. 0.5 unless you change it |
| `--scales LIST` | Resolutions to segment at, 1 unless you change it. `1,0.5` helps when vessels are many voxels wide |
| `--save-vessels FILE` | Also save the vessel map, as `.nii` or `.nii.gz` |

## Making the graph

See [Make the graph](graph.md#settings) for when to change these.

| Option | Meaning |
|---|---|
| `--threshold T` | Voxels above this are vessel. 0 unless you change it |
| `--grid G` | Side of the working voxels. The finest voxel side unless you change it |
| `--block N` | Block side in voxels, 100 unless you change it. Smaller needs less memory |
| `--margin N` | Overlap around a block, 16 unless you change it. At least the largest vessel radius |
| `--threads N` | Processor threads. All unless you change it |
| `--basic` | Leave out the accuracy steps |

`--threshold` and `--grid` are for vessel maps. With `--segment`, use `--probability`.

## Output

| Option | Meaning |
|---|---|
| `--largest-part` | Keep only the largest connected part of the graph, and leave out the small separate pieces |
| `--node-spacing N` | Put the nodes at equal distances along each vessel, N voxels apart |
| `--surface FILE` | Also save smooth vessel walls, as `.glb`, `.ply` or `.stl` |
| `--quiet` | Print nothing but errors |
| `--version` | Print the version |
| `--help` | Print all options |

The program ends with 0 when it worked, 1 when something went wrong, 2 when an option is wrong and 130 when you stopped it.

## Other commands

Each has its own `--help`.

| Command | What it does |
|---|---|
| `vascgraph app [FILE]` | Opens the browser interface |
| `vascgraph check` | Tests the installation. `--segment` includes finding vessels, with the model given as `--model` |
| `vascgraph edit INPUT OUTPUT` | Adds and removes vessels in a vessel map or a graph |
| `vascgraph flow GRAPH [OUTPUT]` | Sets sources and sinks, and saves a directed graph |
| `vascgraph samples` | Lists the [sample scans](samples.md) |
| `vascgraph demo [SAMPLE] [FOLDER]` | Makes the graph of a sample. `--model` sets the model for raw ones, and `--view` shows the result |
| `vascgraph batch SCANS --out FOLDER` | Does many scans |
| `vascgraph compare GRAPH TRUTH` | [Scores a graph](measuring.md#how-good-is-a-graph) against a known one |

## vascgraph batch

```
vascgraph batch scans --out results --segment vesselfm
```

`SCANS` is one folder of scans, or several scans. See [Many scans](pipelines.md#many-scans).

| Option | Meaning |
|---|---|
| `--out FOLDER` | Folder for the results and `summary.csv`. Always needed |
| `--save LIST` | Files for each scan, with commas between: `npz`, `json`, `csv`, `vessels`, `graphml`, `vtp`, `swc`, `glb`, `ply`, `stl`, `map`. `npz,csv,vessels,map` unless you change it |
| `--overwrite` | Run finished scans again |
| `--segment`, `--dark`, `--probability`, `--scales`, `--spacing`, `--unit`, `--channel`, `--margin`, `--largest-part`, `--node-spacing` | As above, the same for all scans |

It ends with 1 when a scan failed.

## vascgraph edit

```
vascgraph edit INPUT OUTPUT [options]
```

[changes a vessel map or a graph by hand](editing.md). With an `OUTPUT` that ends in `.nii` or `.nii.gz` the input is a vessel map,
and otherwise a saved graph. The changes are made in the order in which you write them, and each option can be used several times.
A `PLACE` is `X,Y,Z` from the centre of the first voxel, in the unit of the voxel size, such as `10.5,20,3`.

| Option | Meaning |
|---|---|
| `--edits FILE` | Make the changes in this `.json` file, which the browser interface saves |
| `--radius R` | Radius of the brush, or of the new vessels. Without it, a new vessel takes it from the vessels that it joins |
| `--quiet` | Print nothing but errors |

For a vessel map:

| Option | Meaning |
|---|---|
| `--paint PLACE ...` | Add voxels along a line through these places. Needs `--radius` |
| `--erase PLACE ...` | Take voxels away along a line. Needs `--radius` |
| `--flat AXIS` | Paint and erase only on the slice across `x`, `y` or `z` |
| `--remove-piece PLACE` | Remove everything that is connected to the voxel at this place |
| `--threshold T`, `--spacing X,Y,Z`, `--unit UNIT` | As for making a graph |

For a graph:

| Option | Meaning |
|---|---|
| `--list` | List the vessels with their nodes, the longest first. `--all` prints every line |
| `--add POINT ...` | Add a vessel through these points: places, or for the first and the last also the number of a node to join |
| `--follow VOLUME` | The new vessels follow the vessel in this image or vessel map |
| `--dark` | Vessels in that image are darker than their surroundings |
| `--remove VESSEL ...` | Remove these vessels. Name each by a node inside it, by two linked nodes such as `12-13`, or by a place near it |

Node numbers are always those of the input file, also after a vessel was removed.

## vascgraph flow

```
vascgraph flow GRAPH [OUTPUT] [options]
```

sets where blood enters and leaves a saved graph, and saves the [directed graph](flow.md). Without `OUTPUT` it only lists the sources
and sinks. The output can be the input of the next run: its sources and sinks stay until you change them.

| Option | Meaning |
|---|---|
| `--ends` | List all vessel ends with their node numbers, the widest first |
| `--suggest` | Suggest sources and sinks from the widths of the vessel ends |
| `--vessels KIND` | What the scan shows, for the suggestions: `arteries`, `veins` or `both`. `both` unless you change it |
| `--ask-ai` | Ask an AI model instead. It sends measurements of the graph to Anthropic, and needs your own paid key in `ANTHROPIC_API_KEY` and the `ai` extra. See [Ask AI](browser.md#ask-ai) |
| `--about TEXT` | What the AI should know about the scan |
| `--source NODES`, `--sink NODES` | Blood enters or leaves at these nodes, such as `12,57`. `tree1` means all ends of that tree of wide vessels |
| `--remove NODES` | These are no source or sink. `all` removes every one |
| `--others ROLE` | Make all other vessel ends a `source` or a `sink` |
| `--levels-from NAME` | Count the branching levels from the `sources` or the `sinks` |
| `--largest-part` | Keep only the largest connected part. The node numbers are then those of that part |
| `--all` | Print every line of a long list |
| `--quiet` | Print nothing but errors |

They are applied in this order: `--remove`, the suggestions, `--source` and `--sink`, `--others`.

## vascgraph app

```
vascgraph app [FILE] [options]
```

opens the [browser interface](browser.md), with a volume or a saved graph when you name one.

| Option | Meaning |
|---|---|
| `--mask FILE` | Show only what is inside this mask |
| `--port N` | Port of the local server. A free one unless you choose |
| `--no-browser` | Print the address and do not open the browser |
| `--host ADDRESS` | Address to listen on. Only for containers, where it is `0.0.0.0` |

## Environment variables

| Name | Meaning |
|---|---|
| `ANTHROPIC_API_KEY` | Your key for `--ask-ai` and the Ask AI button |
| `VASCGRAPH_CACHE` | Folder for the weights of the segmentation models |
| `TMPDIR` (on Windows, `TEMP`) | Folder for temporary files, which can be as large as the unpacked volume |
| `OMP_WAIT_POLICY` | How threads wait for each other. VascGraph lets them sleep unless you set this |
