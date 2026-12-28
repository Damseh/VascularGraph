# Sample volumes

These files are cut from open data sets by other groups. Their licences are not the licence of VascGraph.
Please cite the source when you show or use them.

| File | What it is | Source | Licence | Changes |
|---|---|---|---|---|
| `two-photon.nii.gz` | Vessels of a mouse brain, two-photon microscopy | `poon2015_mixedSize1` in [vesselNN_dataset](https://github.com/petteriTeikari/vesselNN_dataset), the version denoised by its authors. P. Teikari et al., *Deep Learning Convolutional Networks for Multiphoton Microscopy Vasculature Segmentation*, arXiv:1606.02382, 2016 | MIT, © 2018 Petteri Teikari. Full text below | Cut to 288 x 288 x 23 voxels; saved as NIfTI with the voxel size of the data set's metadata |
| `two-photon-map.nii.gz` | Vessels of the same block, marked by hand | The same data set, `poon2015_mixedSize1_manualLabel_v2` | The same | The same cut; values 0 and 1 |
| `light-sheet.nii.gz` | Vessels of a mouse cortex, light-sheet microscopy | `control608_l_C2` in [VesselExpress](https://zenodo.org/records/6025935). P. Spangenberg et al., *VesselExpress: Rapid and fully automated blood vasculature analysis in 3D light-sheet image volumes of different organs*, Zenodo, doi:10.5281/zenodo.6025935 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Cut to 160 x 160 x 128 voxels; brightness scaled to 8 bits; saved as NIfTI. The voxel size is that of the heart scan of the same data set, assumed to be the same here |
| `mra.nii.gz` | Arteries at the base of a human brain, time-of-flight MR angiography | Subject 000 of [OpenNeuro ds003949](https://openneuro.org/datasets/ds003949), doi:10.18112/openneuro.ds003949.v1.0.0. T. Di Noto et al., *Towards automated brain aneurysm detection in TOF-MRA: open data, weak labels, and anatomical knowledge*, arXiv:2103.06168, 2021 | CC0 | Cut to 176 x 160 x 70 voxels |
| `mra-head-mask.nii.gz` | The brain in the whole scan of the same subject | Made for VascGraph from that scan with [SynthStrip](https://w3id.org/synthstrip) | CC0 | |

Two whole scans are not in the package. They are downloaded from the place that publishes them when you ask for them:

- `vascgraph.sample("mra-head")`: the whole scan behind `mra.nii.gz`, from OpenNeuro. CC0.
- `vascgraph.sample("mra-kitware")`: `Normal002-MRA` of the Healthy MR Database, which the VascGraph paper of 2020 used, from
  [Kitware](https://data.kitware.com/#item/58a373008d777f0721a64e07). The
  [terms of UNC](https://marron.web.unc.edu/brain-artery-tree-data/) allow research, teaching and medical development. Do not
  pass the scan on. In a publication, cite E. Bullitt et al., *Vessel tortuosity and brain tumor malignancy: a blinded study*,
  Academic Radiology 12:1232-1240, 2005, and write that the MR brain images from healthy volunteers were collected and made
  available by the CASILab at The University of North Carolina at Chapel Hill and were distributed by the MIDAS Data Server at
  Kitware, Inc.

## Licence of the two-photon files

    MIT License

    Copyright (c) 2018 Petteri Teikari

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
