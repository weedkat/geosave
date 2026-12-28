# GeoSave

Alpha geospatial ML library. Breaking changes are fine: migrate the callers,
with no compatibility shims.

## Working together

- A question or correction during design ("why X?", "remove Y?") asks for
  discussion. Show caller code, recommend one option, and edit after a go-ahead.
- Implement the agreed design. Reopen it only with a failing case.
- List anything you added beyond the request.
- The git index, stashes and commits are mine. The working tree is often far
  ahead of HEAD, so run formatters and fixers only on files you edited.

## Design

- Start from a real caller and the dependency's intended use (PyTorch,
  Lightning, xarray, Dask, GeoPandas). Try it on a real object before wrapping it.
- Write steps where they are used. No helper, guard or fallback without a named
  caller or a silent failure it prevents; let dependencies raise their own errors.
- Fix a problem in the layer that owns it. A data defect is fixed in the data.
- Under LightningCLI, `hparams` already hold jsonargparse config dicts.
  Only modules built in Python record objects.

## Style

- Google-style docstrings on public APIs: in/out blocks, Args, Returns, Raises.
- Take names from [GLOSSARY.md](GLOSSARY.md), including its Avoid lists, or from
  the dependency. Update the glossary in the same change as the code.
- `open_*` is lazy storage access, `read_*` a small eager read, `write_*` a write.
- Separate logical steps with blank lines. No comprehensions with several `for`s.

## Invariants

- Extend xarray and GeoPandas through `.gs` and `.stac`.
- Dask arrays stay lazy. Pixel reads, reprojection, resampling and dtype changes
  are explicit. CRS, transform, nodata, dtype and band identity survive round trips.
- `geodata` does not depend on ML. `ml/pipeline/` is framework-independent.
  Models and inference do not use Lightning; see `tests/test_layering.py`.
- `pystac.extensions` is imported only in `geodata/stac/extensions/`.
- Only public namespaces define `__all__`.

## Verification

Run affected tests only; the full suite when I ask. `slow` and `integration`
tests are deselected by default (`-m slow`, `-m integration`).

```bash
uv run pytest <paths>
uv run ruff check <paths> && uv run ruff format --check <paths>
uv run basedpyright <paths>
uv run python scripts/check_doc_examples.py <page>  # after guide changes
```
