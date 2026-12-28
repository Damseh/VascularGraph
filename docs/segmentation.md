---
title: Find the vessels
parent: Guides
nav_order: 3
---

# Find the vessels

The graph is made from a vessel map, a volume where every vessel voxel is marked. If you have a raw image, `segment` makes the
vessel map first. This needs PyTorch, from the [`segment` extra](install.md#3-install) or the Docker image.

<!-- needs weights -->
```python
import vascgraph

vessels = vascgraph.segment("raw.nii.gz")
vascgraph.save_volume(vessels, "vessels.nii.gz")   # to check it in an image viewer
graph = vascgraph.extract(vessels)
```

```
vascgraph raw.nii.gz graph.csv --segment vesselfm --save-vessels vessels.nii.gz
```

A graphics card is used when there is one. Without it, this is by far the slowest step.

> **Check the vessel map before you trust the graph.** A missed vessel is missing from the graph, and two vessels that touch in
> the map are joined in the graph. The **Slices** view of the [browser interface](browser.md) shows the map on the image.

## The models

The models are the published work of other groups. They are not part of the VascGraph method, so cite the one you use:
`vascgraph.MODELS["vesselfm"].citation`.

| Model | Good for | Licence of the weights | Download |
|---|---|---|---|
| `vesselfm` (default) | Microscopy and light-sheet, and MR angiography cropped to the vessels | **Research and non-commercial use only.** This also covers the segmentations it makes, and so graphs made from them. [Terms](https://huggingface.co/bwittmann/vesselFM/blob/main/LICENSE) | 126 MB |
| `vesselsim` | Whole-head MR angiography. It missed most vessels in two-photon stacks | CC BY 4.0 | 522 MB |

## Settings

| Setting | When to change it |
|---|---|
| `vessels="bright"` | `"dark"` when vessels are darker than their surroundings. |
| `threshold=0.5` | Lower it when vessels are missing, raise it when background is picked up. |
| `scales=(1,)` | `(1, 0.5)` also looks at half resolution. It helps when vessels are many voxels wide, and can harm capillaries that are only a few voxels wide. |
| `clip=(1, 99.9)` | Percentiles of the brightness that become black and white. VesselSim uses `(1, 99)`. |
| `min_size=200` | Separate pieces smaller than this many voxels are removed. |
| `grid=None` | Side of the cubic voxels that the model sees. The finest voxel side unless you change it. |

Try settings on a small part of the scan. An array keeps no voxel size, so pass it on:

<!-- needs weights -->
```python
scan = vascgraph.read_volume("raw.nii.gz")
part = scan.data[20:84, 0:96, 0:96]        # z, y, x
vessels = vascgraph.segment(part, spacing=scan.spacing, unit=scan.unit, threshold=0.4)
```

## Whole-head scans: use a brain mask

On a scan of a whole head, scalp and other tissue outside the brain is often taken for vessel. Give `segment` a mask of the brain,
and only what is inside it is used:

<!-- needs weights -->
```python
vessels = vascgraph.segment("angio.nii.gz", model="vesselsim", mask="brain.nii.gz", mask_grow=3)
graph = vascgraph.extract(vessels)
```

```
vascgraph angio.nii.gz graph.csv --segment vesselsim --mask brain.nii.gz --mask-grow 3
```

In the [browser interface](browser.md), open the scan and press **Add a mask**.

- **Where the mask comes from.** VascGraph does not make it. [SynthStrip](https://w3id.org/synthstrip), for example, makes one from
  an MR angiogram. Its own licence applies.
- **What it must look like.** Any file that VascGraph opens, or an array. It must have the same voxels as the scan. Values above 0
  are inside.
- **`mask_grow`** moves the border of the mask outwards, here by 3 mm. The arteries at the base of the brain lie at its border, and a
  tight mask can cut them.
- **What is left out.** Arteries of the neck, face and scalp are outside a brain mask.
- **Use the whole scan and the mask,** not a scan whose skull is cut away already. The cut edge can look like a vessel.
- **A warning about different places** means that the two files disagree on where they lie in the body. Check the mask on the slices.

To try it, two of the [samples](samples.md) are whole heads, and VascGraph has a mask for each:

<!-- needs weights -->
```python
vessels = vascgraph.segment(vascgraph.sample("mra-head"), model="vesselsim", mask=vascgraph.sample_mask("mra-head"), mask_grow=3)
```

The mask works for any other part you want to keep, and for a vessel map:

```python
graph = vascgraph.extract("vessels.nii.gz", mask="part.nii.gz")
```

To see or save the scan without what is outside the mask:

```python
inside = vascgraph.apply_mask("raw.nii.gz", "part.nii.gz")
vascgraph.save_volume(inside, "raw_inside.nii.gz")
```

Even with a mask, thin arteries are often missed. On one public scan with vessels traced by an expert, about half of the traced
length was found (47% within 1 mm).

## Which scans are hard

- **Whole-head MR angiography.** Use a mask, as described above.
- **CT.** Bone looks like vessel too, and masks have not been tested on CT. Do not use either model on a whole-head CT without
  checking the result closely.
- **Thin vessels in two-photon stacks with wide vessels beside them.** Try `scales=(1, 0.5)`. On the sample `two-photon`, this found
  73% of the vessel length marked by hand, and 92% of the graph lay on a marked vessel. This is one sample, so expect other numbers
  on yours.

## Weights

The weights are downloaded on first use and kept in a cache folder:

| System | Folder |
|---|---|
| Linux, Mac | `~/.cache/vascgraph`, or `$XDG_CACHE_HOME/vascgraph` when that is set |
| Windows | `%LOCALAPPDATA%\vascgraph` |

Set `VASCGRAPH_CACHE` to use another folder. `vascgraph.download_weights("vesselfm")` downloads them ahead of time. For a
computer without internet, copy the file there and pass its path as `weights=`.

## Your own segmentation

`extract` takes any vessel map, from any program or model. Every voxel above `threshold` is vessel, so a probability map
works too:

```python
import numpy as np
import vascgraph

probability = np.random.default_rng(0).random((40, 40, 40)) * 0.4
probability[:, 15:23, 15:23] = 0.9
graph = vascgraph.extract(probability, spacing=(1, 1, 1), unit="um", threshold=0.5)
```
