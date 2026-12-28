---
title: Browser interface
parent: Guides
nav_order: 1
---

# Browser interface

```
vascgraph app
```

opens VascGraph in your web browser. `vascgraph app scan.nii.gz` opens a file at once.

![The interface with a graph, coloured by radius](images/app-3d.jpg)

Everything stays on your computer. The page works offline and answers that computer only. The one thing that is downloaded is
the model that finds vessels in raw images, once.

## 1. Open a volume

Drop a file on the page, or use one of the buttons:

- **Choose file** and **Choose folder** copy the data to a temporary folder first.
- **Browse disk** opens files where they are, without a copy. Use it for large volumes.
- **Try an example** makes a small vessel tree.

If the file holds several channels, time points or images, the page asks which one to open. If the file does not state its
voxel size, enter it before you make the graph. Otherwise all lengths are in voxels.

You can also open a saved graph (`.npz` or `.json`). When its volume is already open, the graph is shown on it.

## 2. Make the graph

Choose whether the volume is a **Raw image** or a **Vessel map**. The page makes a guess that you can change.

- For a raw image, choose the model and whether the vessels are brighter or darker than their surroundings. This needs the
  `segment` extra. See [Find the vessels](segmentation.md).
- **More settings** holds the vessel probability, the threshold and the settings described in [Make the graph](graph.md).

Then press **Make graph**. **Stop** ends a run.

**Add a mask** keeps only one part of the scan, such as the brain without the skull. See
[Whole-head scans](segmentation.md#whole-head-scans-use-a-brain-mask).

**Try settings on a small part first.** Move the **Crop** sliders under **Display** and make the graph of that part. Positions
still count from the corner of the whole volume.

## 3. Look and measure

| To | Do this |
|---|---|
| Turn | Drag |
| Zoom | Scroll |
| Move | Hold Shift and drag |
| Measure a vessel | Click it |
| Go to a vessel | Double-click it |

**Slices** shows the graph on the image, slice by slice. This is the best way to check it. The arrow keys move through the
volume.

![The outline of the graph on a slice of the volume](images/app-slices.jpg)

*The sample `two-photon-map`: vessels of a mouse brain, marked by hand. Data: P. Teikari and others,
[vesselNN_dataset](https://github.com/petteriTeikari/vesselNN_dataset), MIT licence.*

The left side lists the numbers of the graph and shows how the vessel length is spread over the radii.

**Distance between nodes** puts the nodes at equal steps along each vessel: 0.5, 1 or 2 voxels, or your own value. The numbers
and the saved files then follow that choice. The original graph is kept, and **As made by the method** brings it back.

**Keep only the largest connected part** leaves out the small pieces that are not connected to the main vessel tree. The page then
says how much of the vessel length is left. The numbers and the saved files follow this choice too, and clearing the box brings
the other parts back.

**Display** changes how things are drawn:

- **Smooth walls** draws the vessels as one surface with rounded branch points. This is for looking only: the graph and all
  numbers stay as they are.
- **Tube for each link** and **Centrelines** show the graph as it was measured.
- **Colour by** radius, vessel or connected part. Colouring by part shows at once where the vessel map has gaps.
- **Junctions**, **Vessel ends** and **Nodes** mark these points.

## 4. Share and save

**Share as one page** saves one HTML file with the 3D view, the slices, the numbers and your notes. It opens in any current
browser without VascGraph and without internet, so you can send it to a colleague. Anyone who gets the file can see everything
in it, so leave the raw image out when it should stay private.

**Save everything** makes a `.zip` with the tables, the graph, the 3D surface, the vessel map, the page, and a text that says how
the result was made, with the same steps as Python code. You can also save each file alone. [Output files](files.md) describes
them.

**Save picture** saves the view, up to four times larger than on the screen, with a scale bar and a colour legend.

## From Python or a notebook

```python
import vascgraph

window = vascgraph.view("vessels.nii.gz")   # or an array, or view(volume, graph)
window.address                              # open this yourself if no page appears
window.graph                                # the graph made in the browser, or None
window.show(graph=vascgraph.extract("vessels.nii.gz"))
window.close()
```

## On another computer

To run it on a server and look at it on your own computer, start it there:

```
vascgraph app --no-browser --port 8200
```

On your computer, run `ssh -L 8200:127.0.0.1:8200 server`, and open the address that the first command printed.

## What it needs

The browser needs WebGL 2, which current Chrome, Edge, Firefox and Safari have. The volume is sent to the browser in pieces, at
the resolution the view needs, so it can be larger than the memory of the graphics card. Volumes in compressed files are
unpacked to the temporary folder first.
