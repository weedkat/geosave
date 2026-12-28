# Contributing

To follow a real call from a guide into the library, start with the
[code walkthrough](walkthrough.md). The [project instructions](https://github.com/weedkat/geosave/blob/main/CLAUDE.md)
cover naming, package boundaries and data flow. See the
[glossary](https://github.com/weedkat/geosave/blob/main/GLOSSARY.md)
for domain terms and the [Markdown index](llms.txt) for agent-readable guides.

## Set up

```bash
git clone https://github.com/weedkat/geosave.git
cd geosave
uv sync
uv run pre-commit install
```

## Check a change

Tests mirror the packages in `src/geosave/`. Start with the relevant test
file, then run the wider checks. The default selection skips tests marked
`slow` or `integration`.

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run basedpyright src/geosave/geodata/io/openers.py
```

Replace the last path with the Python files you changed.

## Check the documentation

Write runnable examples as plain Python fences in execution order. The
[example checker](https://github.com/weedkat/geosave/blob/main/scripts/check_doc_examples.py)
runs each page in a temporary folder containing `sample-scene.tif`,
`training-image.tif` and `training-labels.tif`. Use a titled fence for
a block that needs a live service, a notebook display, user files or a
previous run. Put the prerequisite in the title. The checker skips those
blocks, so verify them separately.

```bash
uv run python scripts/check_doc_examples.py get-started/quickstart.md
uv run python scripts/check_doc_examples.py
uv run python scripts/opener_docstrings.py --check
uv run python scripts/render_examples.py
uv run zensical build
uv run zensical serve
```

The full example check includes the repository README. You can also pass
one or more paths relative to the repository root or `docs/`. Failures
point to the line in the Markdown file. Use `--figures`
with the example checker to regenerate the [sample plots](assets/README.md#figures).
The API reference uses the public exports and source docstrings at build
time. Open the local site, search for your symbol and follow its links.

### Render the gallery

Run `uv run python scripts/render_examples.py` before building or serving a
fresh checkout and after changing an example. It reads saved cells and copies
the YAML recipes from `examples/configs/` into the ignored `docs/examples/`
folder. The offline checker skips that folder. No notebook kernel is started.

Edit the notebook source and keep figure descriptions in `FIGURES` keyed by
cell ID. For an interactive output, save a screenshot under
`docs/assets/examples/` and register its filename and description in
`SCREENSHOTS`. Check the result in the [gallery](examples.md).

### Update opener options

Edit option types and descriptions on the format's `TypedDict`, such as
[`GeoTIFFOpenOptions`](reference/io.md#geosave.geodata.io.GeoTIFFOpenOptions).
Run `uv run python scripts/opener_docstrings.py` to copy the format sections
into `open_raster` and `open_vector` for IDE help. Edit the surrounding
docstrings directly in `geodata/io/openers.py`. Both readers share the
storage options documented on `open_raster`.

## Check Explorer changes

Serve a local map with a synthetic raster, land cover, features and a
temporary COG catalog. Toggle the land cover layer, select a field and
open the catalog raster. The map uses no remote basemap.

```bash
uv run panel serve scripts/smoke_explorer.py --show
```

For a repeatable comparison before and after a change, run the same map
without a browser. Each operation reports median Python time in milliseconds
and total Dask tasks across all repetitions. Compare visible and hidden
zooms to check whether hidden layers still read raster values.

```bash
uv run python scripts/measure_explorer_reactivity.py --repeats 5
uv run python scripts/measure_explorer_reactivity.py --repeats 5 --cache-bytes 0
```

Set `GEOSAVE_PROOF_SIZE` to change the raster width and height for either
command. The default is 2048 pixels.

## Check a notebook

The [notebook guide](examples.md) lists the inputs and outputs of each
lesson. The docs workflow runs Raster basics with two remote GeoTIFFs
and checks the saved NDVI map.

```bash
uv run pytest -m integration tests/examples/test_notebooks.py::test_rasters_runs
```

Use `uv run pytest -m integration tests/examples/test_notebooks.py` for
the land-cover lessons. These tests download data, train models and
contact imagery providers.

## Release

The [release workflow](https://github.com/weedkat/geosave/blob/main/.github/workflows/release.yml)
publishes development builds to TestPyPI from `main` and releases to PyPI
from version tags. Update `src/geosave/__about__.py` and the
[release notes](https://github.com/weedkat/geosave/blob/main/CHANGELOG.md)
together. The tag must match the package version with a `v` prefix.
The GitHub release follows successful PyPI publication.

The [docs workflow](https://github.com/weedkat/geosave/blob/main/.github/workflows/docs.yml)
builds and deploys this site from `main`.
