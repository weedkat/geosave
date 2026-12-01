# Contributing

## Set up

```bash
git clone https://github.com/weedkat/geosave.git
cd geosave
uv sync                       # every extra and the development tools
uv run pre-commit install
```

## Check a change

```bash
uv run pytest                 # slow and integration tests run with -m slow / -m integration
uv run ruff check . && uv run ruff format .
uv run basedpyright <paths>
uv run python scripts/check_doc_examples.py
uv run zensical serve         # these docs at http://localhost:8000
```

## How the code is organized

[`CLAUDE.md`](https://github.com/weedkat/geosave/blob/main/CLAUDE.md) describes
the structure, architecture, dataflow and coding style;
[`GLOSSARY.md`](https://github.com/weedkat/geosave/blob/main/GLOSSARY.md)
defines the project's terms. Both are written for people and coding agents.

## Release

Every push to `main` publishes a development build to TestPyPI. A `v*` tag
publishes a release to PyPI. The docs deploy from `main` to GitHub Pages.
