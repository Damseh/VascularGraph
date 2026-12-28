---
title: Cite
nav_order: 10
---

# Cite

If VascGraph helped your work, please cite the paper on the method:

> R. Damseh, P. Delafontaine-Martel, P. Pouliot, F. Cheriet, F. Lesage. Laplacian Flow Dynamics on Geometric Graphs for
> Anatomical Modeling of Cerebrovascular Networks. *IEEE Transactions on Medical Imaging* 40(1), 381-394, 2021.
> [doi:10.1109/TMI.2020.3027500](https://doi.org/10.1109/TMI.2020.3027500)

```
@article{damseh2021laplacian,
  author  = {Damseh, Rafat and Delafontaine-Martel, Patrick and Pouliot, Philippe and Cheriet, Farida and Lesage, Frederic},
  title   = {Laplacian Flow Dynamics on Geometric Graphs for Anatomical Modeling of Cerebrovascular Networks},
  journal = {IEEE Transactions on Medical Imaging},
  volume  = {40},
  number  = {1},
  pages   = {381--394},
  year    = {2021},
  doi     = {10.1109/TMI.2020.3027500}
}
```

If you started from a raw image, cite the segmentation model as well:

```python
import vascgraph

print(vascgraph.MODELS["vesselfm"].citation)
```

If you report the scores of `compare` or `diadem`, cite [NetMets](https://doi.org/10.1186/1471-2105-13-S8-S7) for `gfnr`, `gfpr`, `cfnr`
and `cfpr`, and the [DIADEM metric](https://doi.org/10.1007/s12021-011-9117-y) for `diadem`.

In your methods, give the version (`vascgraph.__version__`), the voxel size, and any setting you changed. The browser interface
writes these down for you when you save everything.

## Licence

VascGraph is under the [MIT licence](https://github.com/Damseh/VascularGraph/blob/master/LICENSE). The weights of the segmentation
models have [their own licences](segmentation.md#the-models), and those of vesselFM allow research and non-commercial use only.
The 3D view uses [three.js](https://threejs.org), under the MIT licence.
