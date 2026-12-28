---
title: Work on VascGraph
nav_order: 9
---

# Work on VascGraph

## Set up

```
git clone https://github.com/Damseh/VascularGraph.git
cd VascularGraph
python3 -m venv env
source env/bin/activate
pip install ".[test,all]"
python -m pytest tests
```

This needs a [C++ compiler](install.md#1-get-a-compiler). Tests that need the published weights or large public files are skipped
unless you ask for them: set `VASCGRAPH_TEST_WEIGHTS=1` for the weights, and see `tests/get_samples.py` for the files.

GitHub runs the tests on Linux, Mac and Windows for every pull request.

## Where things are

| Folder | Holds |
|---|---|
| `src/vascgraph` | The Python package |
| `src/vascgraph/readers` | One module for each family of file types |
| `src/vascgraph/data` | The sample scans, with their sources and licences |
| `src/vascgraph/web` | The browser interface: a local server in Python, and the page in `static` |
| `src/cpp` | The method in C++. `bind.cpp` connects it to Python |
| `tests` | The tests |
| `docs` | These pages |
| `examples` | Scripts and a notebook to start from |
| `legacy` | The first version, unchanged |

The C++ files follow the [steps of the method](method.md): `volume.hpp` reads blocks, `startgraph.hpp` makes the starting graph,
`solver.hpp` and `graph.hpp` contract and refine it, `recentre.hpp` and `detail.hpp` hold the last steps, `blocks.hpp` runs them block
by block, `surface.hpp` makes the smooth walls, and `remesh.hpp`
and `crossings.hpp` make their triangles even and keep them from crossing.

## Add a file type

Write a function that takes a path and the chosen channel, time point, image and level, and returns a `Volume`. List its endings in
`_READERS` in `src/vascgraph/io.py`, and add a test to `tests/test_formats.py`.

## Change these pages

Each page is a Markdown file in `docs`, and GitHub Pages builds the site from them. The [Python reference](python.md) is made from the
docstrings, so change those and then run:

```
python docs/make_reference.py
```

To see the site on your computer, install Ruby, put these lines in a `Gemfile` outside the repository, and run `bundle install` there:

```
source "https://rubygems.org"
gem "github-pages"
gem "webrick"
gem "rake"
```

Then run `bundle exec jekyll serve --source PATH_TO_REPOSITORY --destination /tmp/site`.
