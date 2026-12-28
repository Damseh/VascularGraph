# vascgraph

> **Looking for the older version?** It is on the [`original-version`](https://github.com/Damseh/VascularGraph/tree/original-version) branch.

Turns a 3D vessel map (a segmented volume) into a graph: centrelines, vessel radii, branch points and
the links between them. The work is done in C++ on all processor cores, block by block, so the volume
does not have to fit in memory.

This is an early version (alpha) of a full rewrite. It can also find the vessels in raw images first, and has an
interface in the web browser. The original code is also in the [`legacy`](legacy) folder, unchanged.

## Install

There are two ways. Docker sets up everything by itself. pip is better if you want to use VascGraph from Python.

### With Docker

Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Mac, Windows) or Docker Engine (Linux), then:

```
git clone https://github.com/Damseh/VascularGraph.git
cd VascularGraph
docker compose up
```

The first start builds the image, which takes a few minutes and about 2 GB of disk. Then open the address that it prints,
with its key. Press Ctrl+C to stop, and run `docker compose up` again to go on another day.

- **Your files:** drop them on the page, or put a folder behind **Browse disk** with
  `VASCGRAPH_DATA=/path/to/scans docker compose up`. In Windows PowerShell, run `$env:VASCGRAPH_DATA="C:\scans"` first.
- **Memory:** Docker Desktop gives containers only part of the computer's memory. Raise it under Settings, Resources for large volumes.
- **After an update** (`git pull`), run `docker compose up --build`.
- **Without the interface:** `docker run --rm -v "$PWD:/data" --user $(id -u):$(id -g) vascgraph vessels.nii.gz graph.csv`
  takes the same options as the command line below.
- **NVIDIA graphics card:** see the notes in the [`Dockerfile`](Dockerfile). Not tried yet.

### With pip

You need Python 3.10 or newer.

```
python3 -m venv vessels
source vessels/bin/activate
pip install "vascgraph[segment] @ git+https://github.com/Damseh/VascularGraph.git"
```

`[segment]` adds PyTorch, a large download. Leave it out if your volumes are already segmented.

This compiles the C++ code, so it needs a compiler:

- **Linux**: `g++` 9 or newer, for example `sudo apt install g++`.
- **Mac**: run `xcode-select --install` and `brew install libomp`, then `export OpenMP_ROOT=$(brew --prefix libomp)` before
  pip. Segmentation needs an Apple processor and macOS 14 or newer, because PyTorch no longer supports other Macs.
- **Windows**: Visual Studio Build Tools with the C++ workload and its Clang tools, and
  `--config-settings=cmake.args=-TClangCL` in the pip command. Docker is easier.

If you were given a ready-made file ending in `.whl`, install that instead: `pip install "<file>.whl[segment]"`. It needs no compiler.

Use a new environment, as above. The first VascGraph (0.1.0) has the same name for pip, which ignores
capital letters, so installing this package beside it replaces it.

The extra `[all]` adds NetworkX and pandas. Readers for all file types come with the normal install. Use Python 3.12
or newer if you can: on 3.10 and 3.11, `.czi`, `.oir` and (3.10 only) newer OME-Zarr files cannot be read.

### Does it work?

```
vascgraph check                      # tests the installation in a few seconds, without a download
vascgraph demo two-photon-map        # a real vessel map to a graph; the files are in vascgraph-demo
vascgraph demo two-photon            # the same from the raw image; needs [segment] and downloads a model once
```

`check --segment` also tests segmentation. In Docker, write `docker run --rm vascgraph check`.

## In the web browser

```
vascgraph app
```

opens the interface in your browser. Drop a file, choose whether it is a raw image or a vessel map, and press
**Make graph**. Raw images need the `segment` extra, described below. You can then turn and zoom the volume and the
graph, check the graph on the slices and click a vessel to measure it.

- **Smooth walls.** The vessels are drawn as one smooth surface with rounded branch points. This is for looking only: the
  graph and all numbers stay as the method made them. **Draw as** also offers a tube for each link and the bare centrelines.
- **Distance between nodes.** Puts the nodes at equal steps along each vessel, 0.5, 1 or 2 voxels or your own value. The
  original graph is kept, and **As made by the method** brings it back.
- **Keep only the largest connected part.** Leaves out the small pieces that are not connected to the main vessel tree, and
  says how much of the vessel length is left. The original graph is kept.
- **Share as one page.** Saves one HTML file with the 3D view, the slices, the numbers and your notes. It opens in any
  current browser without VascGraph and without internet, so you can send it to a colleague.
- **Save everything.** A .zip with the tables, the graph, the 3D surface, the vessel map, the page and a text that says
  how the result was made, with the same steps as Python code. Each file can also be saved alone, and the view as a picture
  with a scale bar.

- Everything stays on your computer: the page works offline and answers that computer only. Only the
  weights of a segmentation model are downloaded, once.
- **Browse disk** opens large files where they are, without a copy. `vascgraph app scan.nii.gz` opens a file at once.
- The volume is sent to the browser in pieces, at the resolution the view needs, so it can be larger than the memory
  of the graphics card. Volumes in compressed files are unpacked to the temporary folder first.
- Crop before making the graph to try settings on a small part. Positions still count from the corner of the whole volume.
- The browser needs WebGL 2, which current Chrome, Edge, Firefox and Safari have.
- On a remote machine, run `vascgraph app --no-browser --port 8200` there and `ssh -L 8200:127.0.0.1:8200 machine`
  on your computer, then open the address it prints.

From Python or a notebook:

```python
window = vascgraph.view("scan.nii.gz")        # or an array, or view(volume, graph)
window.graph                                  # the graph made in the browser
window.close()
```

The 3D view uses [three.js](https://threejs.org), which is included under its MIT licence.

## Quick start

```python
import vascgraph

graph = vascgraph.extract("vessels.nii.gz")
print(graph)
graph.save("vessels.csv")
```

**Samples.** Four small scans of real vessels come with the package, and `vascgraph samples` lists them:

```python
scan = vascgraph.sample("two-photon")       # also "two-photon-map", "light-sheet", "mra"
```

Two whole heads are downloaded when you ask for them: `"mra-head"` (28 MB), and `"mra-kitware"` (26 MB), which is from the
data of the paper and may not be passed on. `vascgraph.sample_mask(name)` gives a brain mask for each.

The [`examples`](examples) folder has a script for each and a [notebook with pictures](examples/quick_start.ipynb).
Their sources and licences are in [`SOURCES.md`](src/vascgraph/data/SOURCES.md).

This draws a small vessel tree and extracts it:

```python
import vascgraph

volume, truth = vascgraph.synthetic_vessels()
graph = vascgraph.extract(volume, spacing=(1, 1, 1), unit="um")
print(graph.summary())
```

From the command line:

```
vascgraph vessels.nii.gz vessels.csv
vascgraph stack.tif vessels.graphml --spacing 0.5,0.5,2 --unit um
vascgraph big.raw big.npz --size 2000,2000,1000 --dtype uint8
```

## In your own code or pipeline

`process` goes from a scan to saved files in one call. `segment` is None for a vessel map, the name of a model, or your
own function:

```python
result = vascgraph.process("scan.tif", "results", segment="vesselfm")     # result.graph, result.vessels, result.files
result = vascgraph.process("scan.tif", segment=lambda scan: scan.data > 80)

rows = vascgraph.process_folder("scans", "results", segment="vesselfm")   # every scan in a folder, and summary.csv
```

```
vascgraph batch scans --out results --segment vesselfm
```

A scan that fails does not stop the others, and finished scans are skipped when the same command is started again.

| To use the graph in | |
|---|---|
| NetworkX | `graph.to_networkx()`, and back with `VesselGraph.from_networkx(g)` |
| pandas | `nodes, edges, vessels = graph.to_pandas()` |
| SciPy | `graph.to_scipy()`, a sparse matrix of link lengths |
| ParaView, VTK | `graph.save("graph.vtp")`, one line for each vessel |
| Tree tools | `graph.save("graph.swc")`. Loops are opened, with a warning |

`compare` scores a graph against a known one, for example one made from vessels marked by hand:

```python
vascgraph.compare(graph, truth)   # found, right, NetMets rates, distance, radius error, branch points
```

## Equal node spacing and smooth surfaces

These make new objects. The graph they start from does not change.

```python
even = graph.resample(1)                 # nodes 1 voxel apart along each vessel; 0.5, 2 or any other value works too
even = graph.resample(5, voxels=False)   # or 5 units of length apart
walls = graph.surface()                  # smooth vessel walls as one closed triangle mesh
walls.save("vessels.glb")                # .glb for PowerPoint and Blender, .ply for ParaView, .stl for printing
```

```
vascgraph vessels.nii.gz vessels.csv --node-spacing 1 --surface vessels.glb
```

A vessel holds a whole number of steps, so the step in each vessel is the nearest one that fits. Junctions and vessel
ends keep their places.

The surface follows a smoothed centreline and a smoothed radius with round cross-sections, and has fillets where vessels
branch. `graph.surface(smooth=2)` is smoother and `smooth=0` keeps the measured lines and radii. Measure on the graph, not
on the surface. The mesh is made for simulation too: `walls.check()` shows that it is closed and that no triangles cross.

## Starting from a raw image

`extract` needs a segmented volume. If you have the raw image, `segment` finds the vessels first:

```python
vessels = vascgraph.segment("raw.nii.gz")
graph = vascgraph.extract(vessels)
vascgraph.save_volume(vessels, "vessels.nii.gz")   # to check it in an image viewer
```

```
vascgraph raw.nii.gz graph.csv --segment vesselfm --save-vessels vessels.nii.gz
```

This needs PyTorch, from the `[segment]` extra or the Docker image. A graphics card is used when there is one. The
weights are downloaded on first use and kept in a cache folder (set `VASCGRAPH_CACHE` to choose it).
`weights=` takes a file that you downloaded yourself, for a computer without internet.

This step uses published models by other groups. It is not part of the VascGraph method. Cite the model you use.

| Model | Good for | Licence of the weights | Download |
|---|---|---|---|
| `vesselfm` (default) | Microscopy and light-sheet, and MR angiography cropped to the vessels | **Research and non-commercial use only.** This also covers the segmentations it makes, and so graphs made from them. [Terms](https://huggingface.co/bwittmann/vesselFM/blob/main/LICENSE) | 126 MB |
| `vesselsim` | Whole-head MR angiography. Missed most vessels in two-photon stacks | CC BY 4.0 | 522 MB |

| Setting | When to change it |
|---|---|
| `clip=(1, 99.9)` | Percentiles of the brightness that become black and white. VesselSim uses `(1, 99)`. |
| `threshold=0.5` | Lower it when vessels are missing, raise it when background is picked up. |
| `scales=(1,)` | `(1, 0.5)` also looks at half resolution. It helps when vessels are many voxels wide, and can harm capillaries that are only a few voxels wide. |
| `vessels="bright"` | `"dark"` when vessels are darker than their surroundings. |
| `min_size=200` | Separate pieces smaller than this many voxels are removed. |

Always look at the segmentation before you trust the graph. On a scan of a whole head, scalp and other tissue
outside the brain is often taken for vessel, so use a brain mask, as described next. CT is the hardest case, because
bone looks like vessel too: do not use either model on a whole-head CT without checking it closely.

## Removing the skull with a mask

If you have a mask of the brain, or of any other part you want, only what is inside it is used:

```python
vessels = vascgraph.segment("angio.nii.gz", model="vesselsim", mask="brain.nii.gz", mask_grow=3)
graph = vascgraph.extract(vessels)

scan = vascgraph.apply_mask("angio.nii.gz", "brain.nii.gz")   # the scan without the skull
vascgraph.save_volume(scan, "angio_brain.nii.gz")
```

```
vascgraph angio.nii.gz graph.csv --segment vesselsim --mask brain.nii.gz --mask-grow 3
```

In the browser, open the scan and press **Add a mask**. The skull disappears from the view, and **Make graph** uses the rest.

- **The mask** can be any file that VascGraph opens. It must have the same voxels as the scan. Every value above 0 is
  inside. You get a warning when NIfTI or MetaImage files say that the two lie in different places.
- **`mask_grow`** moves the border of the mask outwards, here by 3 mm. The arteries at the base of the brain lie at its border,
  and a tight mask can cut them. Arteries of the neck, face and scalp are outside a brain mask and are left out.
- **A segmented volume** works too: `vascgraph.extract("vessels.nii.gz", mask="brain.nii.gz")`.
- **Give `segment` the whole scan** and the mask, not a scan whose skull is already cut away: the cut edge can look like a vessel.
- VascGraph does not make the mask. [SynthStrip](https://w3id.org/synthstrip) makes one from an MR angiogram.

## Input

`read_volume` and `extract` recognise these, as a single file, inside a ZIP file, or as a folder:

| What | Ending | Voxel spacing read from the file |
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
| Raw voxels | `.raw` | no; give the size and the type: `read_volume(path, shape=(x, y, z), dtype="uint8")` |

For `extract`, the input must already be segmented. Every voxel above `threshold` (0 unless you change it) is vessel.

**Several channels, time points or images.** Nothing is guessed. The error lists what is there, and you choose:

```python
volume = vascgraph.read_volume("brain.czi", channel="CD31")   # or channel=2, counted from 0
volume = vascgraph.read_volume("scans.lif", image=1, time=0)
volume = vascgraph.read_volume("brain.ome.zarr", level=2)     # a smaller copy (OME-Zarr, Imaris)
graph = vascgraph.extract(volume)
```

The error is a `vascgraph.ChoiceNeeded`, with the names in `.choices` and the argument to set in `.option`.
Some programs save the slices of a stack as time points; `time="z"` reads them as slices. The command line
has `--channel`, `--time`, `--image` and `--level`.

**DICOM.** Slices are ordered by their position in the body, not by file name. Values are in the unit the scan
states, such as Hounsfield units. Missing slices and tilted scans give a warning.

**Order of the axes.** NumPy arrays have axes z, y, x: slices first. Spacings and positions are always
x, y, z. An array from nibabel has axes x, y, z, so pass `array.transpose()`.

**Voxel spacing.** `spacing=(x, y, z)` replaces what the file says. A spacing that cannot be right, such as
slices 0.0001 µm apart, is ignored with a warning. When there is none, voxels are taken as cubes of side 1 and
a warning says so. Volumes with unequal spacing are resampled to cubic
working voxels as they are read. Their side is the finest spacing; `grid=` changes it.

**Memory.** Uncompressed files are read block by block. Large compressed ones are unpacked to a temporary file
first; set `TMPDIR` if your disk for temporary files is small. Files of Zeiss, Leica, Olympus, MATLAB and MINC
are loaded into memory.

## Output

```python
graph.positions      # one row per node: x, y, z, in the unit of the spacing
graph.radii          # vessel radius at each node
graph.edges          # pairs of node numbers
graph.junctions      # nodes where vessels branch
graph.ends           # nodes where vessels end
graph.n_loops, graph.n_parts, graph.total_length
graph.vessels()      # each vessel between branch points: nodes, length, mean radius, volume, tortuosity
graph.to_networkx()  # needs NetworkX
```

Side branches that leave a vessel within about half its radius of each other share one branch point, because a vessel map
cannot tell them apart from a true crossing. With `accuracy=False` a crossing can be two or three nodes close together.

`graph.save(path)` writes `.csv` (a table of nodes and a table of edges), `.npz`, `.json`, `.graphml`, `.vtp` or `.swc`.
`vascgraph.load("graph.npz")` reads an `.npz` or `.json` file back.

## Settings that matter most

| Setting | Meaning |
|---|---|
| `block=100` | Side of a block in working voxels. Smaller blocks need less memory. |
| `margin=16` | Overlap around a block. Make it at least the largest vessel radius, in working voxels. |
| `threads=None` | Processor threads. All of them by default. The result does not depend on this. |
| `accuracy=True` | Measures radii on the vessel section, recovers lost branches, removes false ones and places branch points. |
| `settings=Settings(...)` | The contraction itself. The defaults fit most volumes. |

The same installed package gives the same graph every time. Builds from another compiler can differ in a
small number of nodes, because the last digits of their arithmetic differ. For a study, use one build throughout.

While threads wait for each other they sleep, so several runs can share a machine. Set `OMP_WAIT_POLICY`
before starting Python to choose otherwise.

## Tests

```
pip install pytest networkx pandas
python -m pytest tests
```

## Cite

R. Damseh, P. Delafontaine-Martel, P. Pouliot, F. Cheriet, F. Lesage. *Laplacian Flow Dynamics on Geometric Graphs for
Anatomical Modeling of Cerebrovascular Networks.* IEEE Transactions on Medical Imaging, 2020.

If you used a segmentation model, cite it as well: `vascgraph.MODELS["vesselfm"].citation`.
