---
title: Install
nav_order: 2
---

# Install

There are two ways. **Docker** sets up everything by itself and suits people who want the browser interface. **pip** is better
if you want to use VascGraph from Python.

| System | Docker | pip |
|---|---|---|
| Linux | yes | yes |
| Mac with an Apple processor | not tried yet | yes |
| Mac with an Intel processor | not tried yet | yes, but without the step that finds vessels in raw images |
| Windows | not tried yet | yes |

## With Docker

Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Mac, Windows) or Docker Engine (Linux). Then run:

```
git clone https://github.com/Damseh/VascularGraph.git
cd VascularGraph
docker compose up
```

The first start builds the image. This takes a few minutes and about 2 GB of disk. Then open the address that it prints,
with its key. Press Ctrl+C to stop, and run `docker compose up` again to go on another day.

**Your files.** Drop them on the page, or put a folder behind **Browse disk**:

```
VASCGRAPH_DATA=/path/to/scans docker compose up
```

In Windows PowerShell, run `$env:VASCGRAPH_DATA="C:\scans"` first and then `docker compose up`.

**Memory.** Docker Desktop gives containers only part of the computer's memory. For large volumes, raise it under Settings,
Resources.

**After an update** with `git pull`, run `docker compose up --build`.

**Without the interface.** This takes the same options as the [command line](command-line.md):

```
docker run --rm -v "$PWD:/data" --user $(id -u):$(id -g) vascgraph vessels.nii.gz graph.csv
```

**NVIDIA graphics card.** The notes at the top of the
[`Dockerfile`](https://github.com/Damseh/VascularGraph/blob/master/Dockerfile) say how to build for one. This has not been tried yet.

## With pip

You need Python 3.10 or newer and a C++ compiler, because pip compiles the C++ code.

### 1. Get a compiler

- **Linux:** `g++` 9 or newer, for example `sudo apt install g++`.
- **Mac:** run these, the last one in the terminal where you will run pip:

  ```
  xcode-select --install
  brew install libomp
  export OpenMP_ROOT=$(brew --prefix libomp)
  ```

- **Windows:** Visual Studio Build Tools with the C++ workload and its Clang tools.

### 2. Make a new environment

```
python3 -m venv vessels
source vessels/bin/activate
```

On Windows, the second line is `vessels\Scripts\activate`.

Use a new environment, because the first VascGraph (0.1.0) has the same name for pip. Installing this version beside it
replaces it.

### 3. Install

```
pip install "vascgraph[segment] @ git+https://github.com/Damseh/VascularGraph.git"
```

On Windows, add `--config-settings=cmake.args=-TClangCL` to this command.

The part in square brackets chooses extras. Leave it out if you don't need any.

| Extra | Adds | You need it for |
|---|---|---|
| `segment` | PyTorch, a large download | Finding vessels in raw images |
| `ai` | The Anthropic package | The [Ask AI](browser.md#ask-ai) button. It also needs your own paid key |
| `all` | NetworkX and pandas | `to_networkx()`, `to_pandas()` and `.graphml` files |

To combine them, write `vascgraph[segment,all]`. The readers for all file types come with the normal install.

If you were given a ready-made file that ends in `.whl`, install that instead. It needs no compiler:
`pip install "<file>.whl[segment]"`.

### 4. Check

```
vascgraph check
```

This tries each part in a few seconds and says what works. Then go on with the [quick start](quick-start.md).

## Which Python version

Use Python 3.12 or newer if you can. On 3.10 and 3.11, `.czi` and `.oir` files cannot be read, and on 3.10 newer OME-Zarr
files cannot be read either.

Finding vessels in raw images on a Mac needs an Apple processor and macOS 14 or newer, because PyTorch no longer supports
other Macs.

## Update or remove

```
pip install --force-reinstall --no-deps "vascgraph @ git+https://github.com/Damseh/VascularGraph.git"
pip uninstall vascgraph
```

The weights of the segmentation models stay in a cache folder. [Finding vessels](segmentation.md#weights) says where it is.
