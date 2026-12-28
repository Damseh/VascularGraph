# Sources of the demo

The scans in the table may be shared publicly, except the deep two-photon stack. No vessel labels were used to make any of the results, and nothing in the results was corrected by hand.

| Example | Scan | Licence of the scan | Vessels found with |
|---|---|---|---|
| Two-photon microscopy, and "How it works" | `poon2015_mixedSize1` from [vesselNN_dataset](https://github.com/petteriTeikari/vesselNN_dataset), Teikari et al. 2016, [arXiv:1606.02382](https://arxiv.org/abs/1606.02382) | MIT, copyright 2018 Petteri Teikari | vesselFM |
| Two-photon, deep stack | Two-photon microscopy of the mouse brain. See the publications below | Not included. No licence for reuse | vesselFM |
| MRI | Subject 01 at 10.5 T, third echo, from [OpenNeuro ds007418](https://openneuro.org/datasets/ds007418), Liu et al. 2026, [doi:10.1002/mrm.70366](https://doi.org/10.1002/mrm.70366) | CC0 | vesselFM |
| MR angiography | Subject 000, a healthy control, from [OpenNeuro ds003949](https://openneuro.org/datasets/ds003949), Di Noto et al. 2023, [doi:10.1007/s12021-022-09597-0](https://doi.org/10.1007/s12021-022-09597-0) | CC0 | VesselSim |
| Blood flow | The sample `mra` of the package: a piece at the base of the brain from the same OpenNeuro ds003949 | CC0 | VesselSim |
| Video of directed graphs, `flow.mp4` and `images/flow.webp` | The sample `mra` of the package: a piece at the base of the brain from the same OpenNeuro ds003949 | CC0 | VesselSim |
| Video of a two-photon stack, `two-photon.mp4` and `images/two-photon-film.webp` | The deep two-photon stack above. See the publications below | Not included. No licence for reuse | vesselFM |

**Models.** [vesselFM](https://github.com/bwittmann/vesselFM) (Wittmann et al.) is limited to research and non-commercial use, and its
[terms](https://huggingface.co/bwittmann/vesselFM/blob/main/LICENSE) also cover what it makes. So `data/two-photon.bin`, `data/mri.bin`,
`data/method.bin`, `data/two-photon-deep.bin`, the video of the two-photon stack and the pictures of these examples are **not** under the MIT licence of this repository: use them for research and
non-commercial purposes only. [VesselSim](https://huggingface.co/e-rain/VesselSim) is CC BY 4.0. The brain masks were made with
[SynthStrip](https://doi.org/10.1016/j.neuroimage.2022.119474) (Hoopes et al. 2022).

**The page** uses [three.js](https://threejs.org), MIT licence, see `LICENSE-three.txt`.

## What was done

- **Two-photon microscopy.** The noise in this copy of the image was already reduced by the authors of the dataset (BM4D). Voxels are
  0.994 x 0.994 x 5 µm. `segment(image, scales=(1, 0.5))`, then `extract`.
- **Two-photon, deep stack.** Only pictures, the graph and the 3D model are here, and they have no licence for reuse. The scan is not in this
  repository. 512 x 512 x 331 voxels of 1.2 x 1.2 x 2.0 µm. The size within a slice is approximate, because the file seems to have been
  resampled after recording. vesselFM at full and half resolution (`scales=(1, 0.5)`), then `extract` with the voxel size and `margin=24`.
  Scans with the same voxel size, objective and depth are described in L. Gagnon et al., *Quantifying the Microvascular Origin of BOLD-fMRI
  from First Principles with Two-Photon Microscopy and an Oxygen-Sensitive Nanoprobe*, Journal of Neuroscience 35(8):3663-3675, 2015. They
  were also used in R. Damseh et al., *Automatic Graph-Based Modeling of Brain Microvessels Captured With Two-Photon Microscopy*, IEEE
  Journal of Biomedical and Health Informatics 23(6):2551-2562, 2019, [doi:10.1109/JBHI.2018.2884678](https://doi.org/10.1109/JBHI.2018.2884678),
  and in the 2020 paper of this method, [doi:10.1109/TMI.2020.3027500](https://doi.org/10.1109/TMI.2020.3027500).
- **How it works.** A piece of 210 x 210 x 111 voxels of the vessel map above, without pieces smaller than 1500 voxels. The dots follow
  the starting nodes through the contraction of the C++ code, started here in one block with nodes for groups of up to 2 x 2 x 2 voxels.
- **MRI.** Veins are dark lines on an uneven background, so the brightness was evened out first: each voxel was compared with the
  brightest tissue around it. vesselFM then ran at half the voxel size (`grid=0.25`). Only veins at least 18 mm below the brain surface are
  shown, in a slab of 22 mm, because the model also marked folds of the brain surface. Some flat false pieces remain near the midline.
- **MR angiography.** Run twice with VesselSim, once on the whole scan and once with a brain mask from SynthStrip:
  `vascgraph scan.nii.gz graph.npz --segment vesselsim --mask brain.nii.gz --mask-grow 3 --save-vessels vessels.nii.gz`.
  Red is the result with the mask. Grey is what the run without the mask found in addition. The large neck arteries end where the mask
  ends, and some small loose pieces and false ones remain.
- **Comparison with an expert** (`images/kitware.jpg`). Subject Normal002 of the healthy MR database of the CASILab, The University of
  North Carolina at Chapel Hill, distributed by Kitware, with the same two commands. The vessel tree of the dataset was used only for the
  comparison. The scan and the tree may not be redistributed, so they are not in this repository: get them from the
  [dataset's page](https://marron.web.unc.edu/brain-artery-tree-data/). Reference: Bullitt et al., *Vessel tortuosity and brain tumor
  malignancy: a blinded study*, Academic Radiology 12:1232-1240, 2005.

The files in `data/` hold a smaller copy of each scan, the vessel map, the graph and the smooth walls, packed for the viewer. The file of the
deep two-photon stack holds only the graph and the walls.
- **Video of directed graphs.** The real browser interface, filmed step by step. Waiting times are cut, and finding the vessels, about 40 seconds
  on 4 processor cores, is sped up. Sources and sinks are the suggestions of VascGraph from the vessel widths, not checked by an expert.
  Sink 2 (node 36) is changed to a source only to show how. The commands at the end give the same graph, directions and levels.
- **Blood flow, in the 3D demo.** The light in the vessels shows the direction only, not the speed. In the MR angiography piece, the sources and
  sinks are the suggestions of VascGraph. In the deep stack, the widest vessel tree is the source and all other wide ends are sinks.
- **Video of a two-photon stack.** The real browser interface, filmed step by step with the deep stack above. For the film, the 3D view is
  turned so that the brain surface is on top. The interface itself opens such a stack lying on its side. The voxel size, 1.2 x 1.2 x 2.0 µm, is given first,
  and vesselFM runs with "Look for thick vessels too" and a block overlap of 24. Waiting times are cut or sped up. The sources and sinks were
  picked from the suggested wide ends: the widest vessel tree is the source, all others are sinks. No expert has checked them. The last part, the
  light and the travel inside, is drawn with the 3D demo from the graph that was made in the film.
