---
title: Open your images
parent: Guides
nav_order: 2
---

# Open your images

Every function that takes a volume also takes a file path or a NumPy array. `read_volume` opens a file without doing anything
else, so you can check what was read:

```python
import vascgraph

volume = vascgraph.read_volume("vessels.nii.gz")
print(volume)
```

```
Volume('vessels.nii.gz': 96 x 96 x 96 voxels (x, y, z), uint8, spacing 1 x 1 x 1 um)
```

`volume.data` is the array, `volume.spacing` the voxel size and `volume.unit` its unit.

## File types

These are recognised as a single file, inside a ZIP file, or as a folder.

| What | Ending | Voxel size read from the file |
|---|---|---|
| NIfTI, Analyze | `.nii`, `.nii.gz`, `.hdr` + `.img` | yes |
| NRRD, MetaImage | `.nrrd`, `.nhdr`, `.mha`, `.mhd` | yes |
| DICOM | a folder, a ZIP file, `.dcm`, `.ima` | yes |
| TIFF: ImageJ, OME, BigTIFF, plain | `.tif`, `.tiff`, `.btf` | when ImageJ or OME-TIFF gives it |
| One image for each slice | a folder of TIFF, PNG, BMP, JPEG or JPEG 2000 | only from a SkyScan log |
| OME-Zarr | `.ome.zarr` folder, `.zarr.zip`, `.ozx` | yes |
| Imaris | `.ims` | yes |
| Zeiss | `.czi` (Python 3.12 or newer), `.lsm` | yes |
| Nikon | `.nd2` | yes |
| Leica | `.lif` | yes |
| Olympus, Evident | `.oir` (Python 3.12 or newer), `.oib`, `.oif` | yes |
| HDF5 | `.h5`, `.hdf5` | when `element_size_um` is there |
| MATLAB | `.mat` | no |
| NumPy | `.npy`, `.npz` | no |
| Amira, Avizo | `.am` | yes |
| Scanco | `.isq` | yes |
| MINC, FreeSurfer | `.mnc`, `.mgh`, `.mgz` | yes |
| VTK | `.vti`, `.vtk` | yes |
| Raw voxels | `.raw` | no; give the size and the type |

A `.raw` file has no header, so say what is in it:

```python
volume = vascgraph.read_volume("scan.raw", shape=(96, 96, 96), dtype="uint8")   # x, y, z
```

For a folder with one image for each slice, the file names need numbers, such as `slice_001.tif`. The numbers give the order.

## Voxel size

The voxel size decides every length and radius, so check it. It is always given as x, y, z:

```python
graph = vascgraph.extract("vessels.nii.gz", spacing=(0.5, 0.5, 2), unit="um")
```

`spacing` replaces what the file says. When there is no voxel size at all, voxels are taken as cubes of side 1 and a warning
says so. A voxel size that cannot be right, such as slices 0.0001 µm apart, is ignored with a warning.

Volumes with unequal sides are resampled to cubic working voxels as they are read. Their side is the finest voxel side, and
`grid=` changes it. You don't have to resample anything yourself.

## Order of the axes

NumPy arrays have the axes z, y, x: slices first. Voxel sizes and the positions of the graph are always x, y, z.

An array from nibabel has the axes x, y, z, so turn it around with `array.transpose()`. This is not needed when VascGraph reads
the file itself.

## Several channels, time points or images

VascGraph does not guess. The error lists what the file holds, and you choose:

<!-- not run -->
```python
volume = vascgraph.read_volume("brain.czi", channel="CD31")   # or channel=2, counted from 0
volume = vascgraph.read_volume("scans.lif", image=1, time=0)
volume = vascgraph.read_volume("brain.ome.zarr", level=2)     # a smaller copy (OME-Zarr, Imaris)
```

Some programs save the slices of a stack as time points. `time="z"` reads them as slices.

In a program, catch the error and offer the choices:

<!-- not run -->
```python
try:
    volume = vascgraph.read_volume(path)
except vascgraph.ChoiceNeeded as e:
    print(e.option, e.choices)   # such as: channel ['DAPI', 'CD31']
```

## DICOM

Give the folder that holds the slices. They are ordered by their position in the body, not by file name. Values are in the unit
the scan states, such as Hounsfield units. Missing slices and tilted scans give a warning.

## Large files

Uncompressed files are read block by block and never loaded as a whole. Large compressed files are unpacked to a temporary file
first. Set the environment variable `TMPDIR` to another folder if your disk for temporary files is small.

Files of Zeiss, Leica, Olympus, MATLAB and MINC are loaded into memory.
