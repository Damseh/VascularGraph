---
title: Problems and answers
nav_order: 7
---

# Problems and answers

Run `vascgraph check` first. It says which part does not work.

## Install

**pip stops with an error about CMake or a compiler.** The C++ compiler is missing or too old. See
[Get a compiler](install.md#1-get-a-compiler). Docker avoids this step.

**On a Mac, OpenMP is not found.** Run `brew install libomp` and `export OpenMP_ROOT=$(brew --prefix libomp)`, then pip in the
same terminal.

**`import VascGraph` fails.** That is the name of the first version. The new one is `import vascgraph`. See
[Coming from the first version](first-version.md).

**Segmentation says that it needs PyTorch.** Run `pip install "torch>=2.6"`. On a Mac with an Intel processor there is no current
PyTorch, so make the vessel map on another computer.

## Opening files

**"gives no voxel spacing".** The file does not say how large a voxel is. Pass `spacing=(x, y, z)` and `unit`, or
`--spacing X,Y,Z --unit um`.

**"holds 3 channels … Choose one with channel=".** Do what it says: `read_volume(path, channel=1)`.

**The volume has the wrong shape, or is turned.** An array needs the axes z, y, x. See
[Order of the axes](input.md#order-of-the-axes).

**No space left for temporary files.** Large compressed files are unpacked first. Set `TMPDIR` (on Windows, `TEMP`) to a
folder on a larger disk.

## Results

**The graph is empty, or is one large lump.** The volume is probably a raw image. Use `segment` first, or set `threshold`. In a
vessel map, everything above `threshold` is vessel, so check that the background is 0.

**There are many small parts.** The vessel map has gaps. Lower the `threshold` of `segment`, or improve your own segmentation.
Colour by connected part in the browser interface to see where they are.
`graph.largest_part()` keeps only the main vessel tree.

**Skin or bone of the head shows up as vessels.** Use a brain mask. See
[Whole-head scans](segmentation.md#whole-head-scans-use-a-brain-mask).

**"the mask has … voxels and the volume has …".** The mask belongs to another scan or was resampled. Make it from the scan itself.

**There are too many short branches or loops.** The vessel map has a rough surface or holes. Look at it in the slices view.
Smoothing the map, or filling its holes, usually helps more than any setting.

**Thick vessels look wrong.** Set `margin` to at least the radius of the thickest vessel, in voxels.

**All lengths are off by the same factor.** Check the voxel size with `print(vascgraph.read_volume(path))`.

**A capillary loop is missing.** Loops smaller than `polygon_area` are closed. See
[Settings of the contraction](method.md#settings-of-the-contraction).

## Speed and memory

**It runs out of memory.** Make `block` smaller, for example 64, and save the volume in an uncompressed file such as `.nii`. For a
first look, read a smaller copy with `level=` when the file has one, or cut out a part.

**Segmentation is slow.** Without a graphics card, it is by far the slowest step. Try your settings on a small part first.

## Browser interface

**The page is blank or says that WebGL is missing.** Update the browser, or allow hardware acceleration in its settings.

**It says that the key is wrong, or refuses to open.** Use the whole address that the program printed. It has a new key at every
start.

## Still stuck?

[Open an issue](https://github.com/Damseh/VascularGraph/issues) with what `vascgraph check` prints, the command
you ran, and the full error text. Do not attach images of patients.
