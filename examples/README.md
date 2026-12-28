# Examples

Each script runs as it is on a sample scan that comes with VascGraph, and writes to a folder `results` where you start it.
Change the line with `scan` to use your own file.

```
vascgraph check                  # does the installation work? A few seconds, no download
python 1_vessel_map.py
```

| Script | Shows | Needs PyTorch |
|---|---|---|
| [`1_vessel_map.py`](1_vessel_map.py) | A vessel map to a graph: numbers, tables, files | no |
| [`2_two_photon.py`](2_two_photon.py) | A raw two-photon stack: segment, graph, save, and compare with vessels marked by hand | yes |
| [`3_light_sheet.py`](3_light_sheet.py) | A raw light-sheet block with a dense capillary network | yes |
| [`4_mr_angiogram.py`](4_mr_angiogram.py) | A raw MR angiogram of brain arteries | yes |
| [`5_many_scans.py`](5_many_scans.py) | A folder of scans with one table of results | no |
| [`6_in_your_pipeline.py`](6_in_your_pipeline.py) | Your own segmentation, and the graph in NetworkX, pandas, SciPy and ParaView | no |
| [`7_whole_head.py`](7_whole_head.py) | A raw scan of a whole head, with a brain mask. Downloads the scan. About 3 minutes | yes |
| [`quick_start.ipynb`](quick_start.ipynb) | A notebook with pictures. It can be read here on GitHub | no |

Without Python code, `vascgraph demo two-photon results` does the same as the second script. `vascgraph samples` lists
the scans.

PyTorch comes with `pip install "vascgraph[segment]"`. The first segmentation downloads a model of 126 MB. Without a
graphics card, each small sample then takes about a minute or less on four processor cores. This model, vesselFM, and the vessel
maps it makes are for research and non-commercial use only.

The sources and licences of the scans are in [`SOURCES.md`](../src/vascgraph/data/SOURCES.md). The hand-made labels are used
only to check a result, never to make it.
