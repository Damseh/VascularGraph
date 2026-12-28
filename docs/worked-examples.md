---
title: Worked examples
parent: Samples and quick test
nav_order: 1
---

# Worked examples

Four scans, each taken from the raw image to the graph. Click a picture to turn the result in 3D in your browser. No vessel labels were used
to make these graphs, and nothing was corrected by hand.

## Two-photon microscopy, mouse cortex

[![Raw scan, vessels found, graph and 3D model of a two-photon stack](../demo/images/two-photon.jpg)](../demo/?sample=two-photon)

A stack 0.5 mm wide and 0.1 mm deep: 389 vessels, 162 junctions, 15.8 mm in total. The sample `two-photon` is a smaller cut of the same
data set, so you can run the same steps yourself:

```
vascgraph demo two-photon results
```

## Two-photon microscopy, deep stack

[![Raw scan, vessels found, graph and 3D model of a deep two-photon stack](../demo/images/two-photon-deep.jpg)](../demo/?sample=two-photon-deep)

A whole stack of a mouse brain, 512 x 512 x 331 voxels of 1.2 x 1.2 x 2.0 µm, from the surface down to the capillaries: 2,794 vessels, 1,576
junctions, 171 mm in total. 97% of the length is in one connected network. Some faint capillaries are missed, and so is a wide, dim vessel
at one edge.

The scan is as in Gagnon et al. 2015 and Damseh et al. 2019 and 2021 ([references](https://github.com/Damseh/VascularGraph/blob/master/demo/SOURCES.md)).
It does not come with VascGraph. For a scan of this kind, use the same settings:

```
vascgraph batch scan.nii.gz --out results --segment vesselfm --scales 1,0.5 --margin 24 --spacing 1.2,1.2,2 --unit um
```

`--scales 1,0.5` also looks at half resolution, which helps with the wide vessels. `--margin` is at least the largest vessel radius in voxels.
Give your own voxel size in `--spacing`.

## MRI, deep veins of a human brain

[![Raw scan, veins found, graph and 3D model of an MRI scan](../demo/images/mri.jpg)](../demo/?sample=mri)

A T2*-weighted scan at 10.5 tesla, without contrast agent: 1,524 vessels, 754 junctions, 7.0 m in total. The veins are dark lines, and the
uneven brightness was corrected before the vessels were found. This is a slab 22 mm thick, with only the veins 18 mm or more below the brain
surface. For dark vessels, use `--dark`.

## MR angiography, brain arteries without the skull

[![Vessels of the whole head, then only those inside the brain mask, then the graph and the 3D model](../demo/images/mask.webp)](../demo/?sample=mra)

Grey is what is also found in the scalp, face and neck. Red is what stays with a [brain mask](segmentation.md#whole-head-scans-use-a-brain-mask):
164 vessels, 65 junctions, 2.4 m in total. The sample `mra-head` is the same scan, and `demo` uses its mask:

```
vascgraph demo mra-head results
```

## Sources and terms

> The first three examples were made with vesselFM, so their graphs, 3D models and pictures are for
> [research and non-commercial use only](segmentation.md#the-models). The deep two-photon stack has no licence for reuse.

The scans, their authors and licences, and the steps for each one are in the
[sources of the demo](https://github.com/Damseh/VascularGraph/blob/master/demo/SOURCES.md).
