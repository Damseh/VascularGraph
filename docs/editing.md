---
title: Change it by hand
parent: Guides
nav_order: 5
---

# Change it by hand

No model finds every vessel, and a flow simulation needs a network without gaps and without false vessels. You can repair both the
**vessel map**, voxel by voxel, and the **graph**, vessel by vessel.

Change the vessel map first and the graph after it. A graph that is made again starts without your changes to the graph before it.

## In the browser

Press **Edit** above the picture, and choose **Vessel map** or **Graph**. Both work on the slices and in the 3D view. **Undo** and
**Redo** go back and forth through the last 100 changes, also with Ctrl+Z and Ctrl+Y.

### The vessel map

![Adding vessel voxels on a slice, with the vessel map in blue on the raw image](images/edit-slice.jpg)

*The sample `two-photon` ([Teikari et al. 2016](https://github.com/petteriTeikari/vesselNN_dataset)). The vessel map lies over the raw
image in blue. We cut a gap into one vessel to show how to fill it.*

| Tool | On the slices | In the 3D view |
|---|---|---|
| **Add** | Drag to fill voxels | Drag along a vessel. To close a gap, drag from one vessel to the other |
| **Erase** | Drag to clear voxels | Drag along a vessel |
| **Piece** | Click to remove everything that is connected to that voxel | The same |

- On the slices, **This slice** changes only the slice you see. **Ball** also reaches into the slices beside it.
- **Brush radius** sets the size. The keys `[` and `]` change it too.
- Hold Shift and drag to move the picture. In the 3D view, drag beside the vessels to turn it.
- The slices are more exact. In the 3D view, the brush can only start on a vessel, and it paints at the depth of that vessel.

Then press **Make graph from map**. Your file does not change: **Save vessel map** saves the new map.

A raw image needs a vessel map first. Find the vessels with a model, open a map that you made elsewhere, or start with an empty one.

### The graph

![A new segment from one node to another, in green](images/edit-graph.jpg)

*The same sample. The new segment closes the gap in the graph.*

**Add** makes a new segment:

1. Click the node where it starts: a junction, an end or any other node.
2. Click where it goes. Click another node to join it there, or click a free place. More clicks make it longer.
3. The green line shows the result. Press **Add segment**, or Enter.

With **Follow the vessel in the image**, the segment follows the brightest way between your clicks, or the middle of the mapped
vessel. Without it, it runs straight from click to click. On the slices you can go to another slice between two clicks, which places
a free point exactly.

The radius comes from the vessel whose end you continue. A side branch gets a typical radius of the graph, and never one wider than the vessel it
leaves. Enter a **Radius** to set it yourself.

**Remove** takes segments away. A segment runs from one branch point or end to the next. Click one or several, and press **Remove**
or the Delete key. **Choose all connected** adds everything that is connected to them, for a piece that does not belong there.

### Directions follow

When the graph has [sources and sinks](flow.md), each change finds the directions again. A source or sink at an end that you make
longer moves to the new end. When its end is gone, because you joined or removed it, the source or sink goes too, and the page tells you. Check the
list before you save.

## In Python

These are the functions that the browser uses. They return a new map or graph and leave the old one as it is. Places are x, y, z in the unit
of the voxel size, like `graph.positions`.

```python
import vascgraph

vessels = vascgraph.read_volume("vessels.nii.gz")
vessels = vascgraph.paint(vessels, [(40, 52, 30), (48, 55, 30)], radius=3)   # a line from place to place
vessels = vascgraph.paint(vessels, (90, 20, 30), radius=5, erase=True, flat="z")   # on one slice
vessels = vascgraph.remove_piece(vessels, (12, 80, 44))
vascgraph.save_volume(vessels, "vessels_fixed.nii.gz")

graph = vascgraph.extract(vessels)
graph = graph.add_vessel([120, 344], follow="raw.nii.gz")      # from node 120 to node 344
graph = graph.add_vessel([88, (60, 71, 35)], radius=2.5)       # from node 88 to a free end
graph = graph.remove_vessels([17, (512, 513), (30.5, 40, 12)]) # by a node, two linked nodes, or a place
flow = graph.directed(sources=[3], sinks=[40, 41])
```

After `remove_vessels` the remaining nodes have new numbers. After `add_vessel` they keep theirs.

## On the command line

```
vascgraph edit vessels.nii.gz fixed.nii.gz --radius 3 --paint 40,52,30 48,55,30
vascgraph edit graph.npz --list
vascgraph edit graph.npz fixed.npz --add 120 344 --follow raw.nii.gz --remove 17
```

[Command line](command-line.md#vascgraph-edit) lists all options.

## Make the same changes again

The browser keeps a list of your changes. **Save everything** puts it into `NAME_edits.json`, and it is also the button **Your changes**. With
it, others can repeat your result from the same scan:

```python
vessels = vascgraph.edit("vessels.nii.gz", "scan_edits.json")
graph = vascgraph.edit(vascgraph.extract(vessels), "scan_edits.json")
```

`vascgraph edit INPUT OUTPUT --edits scan_edits.json` does the same. A saved graph also holds its changes, in `graph.info["edits"]`.
