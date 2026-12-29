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

Your files stay on your computer. The page works offline and answers that computer only. The model that finds vessels in raw
images is downloaded once. Nothing about your scan is sent anywhere, unless you press [Ask AI](#ask-ai), which sends measurements
of the graph.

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
- **Colour by** radius, vessel, branching level or connected part. Colouring by part shows at once where the vessel map has gaps.
- **Junctions**, **Vessel ends** and **Nodes** mark these points.

**Scans open upright.** When the file says where the head is, the head is on top. When it does not, the last slice of a scan of a
body (30 mm or more, in mm) is on top, and the first slice of any other volume, because microscopes start at the surface. If your
scan opens the wrong way up, choose another side under **Display**, **On top**. The shared page and a saved graph keep your choice.

## 4. Set the blood flow direction

A flow simulation needs to know where blood enters the graph (**sources**) and where it leaves (**sinks**). There can be several
of each. With them, VascGraph makes a **directed graph**: every vessel gets a direction and a branching level.

![A directed graph: colours show the branching level, white marks sources and yellow marks sinks](images/app-flow.jpg)

*Vessels that vesselFM found in a two-photon scan of a mouse brain. The sources were chosen only to show the page: they are not
confirmed arteries. Scan: P. Teikari and others, [vesselNN_dataset](https://github.com/petteriTeikari/vesselNN_dataset), MIT licence.*

1. **Say what the scan shows**: arteries, veins, or arteries, capillaries and veins.
2. **Choose the sources and sinks.** Use any of these ways, and mix them:
   - **Suggest for me** proposes them from the widths of the vessel ends. This runs on your computer.
   - **Ask AI** lets an AI model study the graph. See [below](#ask-ai).
   - **Click a vessel** in the 3D view near its open end, and choose Source or Sink on the card.
   - **All other ends** makes every end without a role a sink, or a source.
3. **Check the list.** Each source and sink has a row with its node number, its radius and the reason. Click its name to go to it
   in the 3D view, where white marks sources, yellow marks sinks, and a label gives the name. Change its role or remove it in
   the row.
4. Press **Make the directed graph**.

To change something later, change the roles and press **Make the directed graph again**. Until then, the view and the files show
the earlier version, and **Undo changes** goes back to it.

> **Suggestions can be wrong.** They come from the shape of the graph alone. Where a scan shows arteries and veins together, the shape
> cannot tell one from the other, so the page asks you to decide.

What the page then shows:

- **Colour by branching level.** Level 1 leaves a source, and each branch point adds one. There are eight colours, and they start
  again after level 8. **Levels in colour** turns the later levels grey.
- **Flow arrows.** White: the sources and sinks alone fix the direction. Grey: the vessel is part of a loop, so the direction is an
  estimate that also depends on the radii.
- **Dead ends**: vessels that no path from a source to a sink goes through.

All of this is saved in the graph files, with the sources, the sinks and the reasons. Open the saved `.npz` or `.json` file to go
on with it. [Blood flow direction](flow.md) explains the method and the same steps in Python.

### Ask AI

This sends measurements of the graph to Anthropic, a company that runs AI models. It needs your own API key from
[platform.claude.com](https://platform.claude.com), and each request is paid from your account. The model returns sources and sinks
with reasons, and nothing is used until you press **Make the directed graph**.

- **Sent:** positions, radii and lengths of vessels, and what you write about the scan.
- **Not sent:** the image and the file name.
- **The key** is not saved. To avoid typing it, set `ANTHROPIC_API_KEY` before you start VascGraph.
- Anthropic keeps requests to this model for up to 30 days. Check that your data rules allow this.

It needs one more package: `pip install "anthropic>=2.2"`. The Docker version has it. The text you write about the scan helps most,
for example "mouse cortex, z = 0 is the brain surface".

## Change it by hand

**Edit** opens the tools that add and remove vessels, in the vessel map and in the graph. [Change it by hand](editing.md) describes
them.

## 5. Share and save

**Share as one page** saves one HTML file with the 3D view, the slices, the numbers and your notes. It opens in any current
browser without VascGraph and without internet, so you can send it to a colleague. Anyone who gets the file can see everything
in it, so leave the raw image out when it should stay private.

**Save everything** makes a `.zip` with the tables, the graph, the 3D surface, the vessel map, the page, and a text that says how
the result was made, with the same steps as Python code. You can also save each file alone. [Output files](files.md) describes
them.

**Save picture** saves the view, up to four times larger than on the screen, with a scale bar, a colour legend, and the labels of sources and sinks.

## From Python or a notebook

```python
import vascgraph

window = vascgraph.view("vessels.nii.gz")   # or an array, or view(volume, graph)
window.address                              # open this yourself if no page appears
window.graph                                # the graph made in the browser, or None
window.vessels                              # a copy of the vessel map, with your changes, or None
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
