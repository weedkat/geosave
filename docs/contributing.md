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
uv run zensical build
uv run zensical serve
```

The full example check includes the repository README. Use `--figures`
with the example checker to regenerate the [sample plots](assets/README.md#figures).
The API reference uses the public exports and source docstrings at build
time. Open the local site, search for your symbol and follow its links.

## Check a notebook

The [notebook guide](examples.md) lists the inputs and outputs of each
lesson. The docs workflow runs the opening map section of Raster basics
with live Earth Search imagery. Run the second test for the full notebook,
including the teaching data download.

```bash
uv run pytest -m integration tests/examples/test_notebooks.py::test_raster_map_runs
uv run pytest -m integration tests/examples/test_notebooks.py::test_rasters_runs
```

Use `uv run pytest -m integration tests/examples/test_notebooks.py` for
the land-cover lessons. These tests download data, train models and
contact imagery providers.

## Release

The [release workflow](https://github.com/weedkat/geosave/blob/main/.github/workflows/release.yml)
publishes development builds to TestPyPI from `main` and releases to PyPI
from version tags. The [docs workflow](https://github.com/weedkat/geosave/blob/main/.github/workflows/docs.yml)
builds and deploys this site from `main`.
