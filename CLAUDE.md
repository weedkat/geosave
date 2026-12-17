# GeoSave

GeoSave is a geospatial ML library. Users prepare, publish and explore data,
train a built-in or custom model, and release it with a prediction pipeline.
GeoSave is in alpha. When replacing a design, migrate its callers directly.

## Naming

A reader should be able to follow the data flow from the names alone.
Use the shortest name that makes the domain meaning clear at the call site.
Avoid repeating details already clear from the receiver, arguments or unpacked values.

- Name variables and parameters for what they hold. Distinguish scope
  (`chip_logits`, `source_logits`), mapping keys (`layers_by_label`) and
  units (`shadow_distance_m`) where they matter.
- Give distinct values distinct names. Use `class_map` for the mapping from
  IDs to names and `class_ids` for the raster of predicted IDs.
- Name a class for the concept it represents or the responsibility it owns.
  A `GeoRegion` describes a region. A `RasterMerger` merges chip values.
- Name a function for the operation and its object, such as `iter_temporal`
  or `open_raster_tree`. A method can rely on its receiver, as in
  `merger.merge(source_index)`. Pair inverses such as `from_config` and `to_config`.
- Use `open_*` for storage access, `read_*` for context readers and `write_*`
  for writes. Use `logits` for the dense and classification model output,
  `estimates` for regression values in the pipeline,
  `raw_outputs` in shared code and `output` for the task result.
- Use [GLOSSARY.md](GLOSSARY.md) for domain terms and keep it in sync with
  the code. Preserve dependency conventions such as `freq` and `index`.
  Keep familiar shorthand when the call site makes it clear, as in
  `mask_with_np` for NumPy arrays and `mask_with_da` for DataArrays.

## Where to look

Start in `src/geosave/`. Tests mirror the source under `tests/`.
For a runnable example, [trace a map or prediction](docs/walkthrough.md)
from public call to source and tests. Before running a notebook, check its
[inputs and outputs](examples/README.md). For guide changes, run the
[documentation checks](docs/contributing.md#check-the-documentation).

| Area | Start here |
| --- | --- |
| Public API | `__init__.py`, `errors.py`, `typing.py`, `geodata/register.py` |
| Rasters | `geodata/raster/` for xarray accessors, attrs, context, features, transforms, temporal grouping and chipping |
| Products | `geodata/products/` for raster acquisition and `geodata/products/stac/` for ODC loading, metadata stamps, built-in STAC products and their providers |
| Vectors and regions | `geodata/vector/` for GeoPandas `.gs` and `.stac` accessors, `geodata/region/` for GeoRegion and geocoding |
| Files | `geodata/io/` dispatches to `geodata/raster/io/` and `geodata/vector/io/` |
| Storage | `geodata/utils/storage.py` resolves local and remote `URLPath` values with UPath and fsspec |
| STAC | `geodata/stac/` for Items, search, catalog conversion and publishing. Keep `pystac.extensions` imports in `geodata/stac/extensions/` |
| Maps | `geodata/viz/` for static plots and the interactive HoloViews and Panel Explorer |
| Prediction | `ml/pipeline/` for AutoPipeline and shared components, `ml/pipeline/typing.py` for base input and output types, and `ml/torch/pipelines/` for PyTorch inference |
| Models | `ml/torch/models/` for `modules/encoder/`, `modules/decoder/`, `modules/head/` and `architectures/`. Task factories live in `factory/`. See `composition/` for `Model`, `Module`, `ModelBuilder` and `Published`. |
| Training | `ml/torch/tasks/<task>/<method>/` for Lightning. Follow the supervised segmentation method |
| Workspace | `cli/create.py` and `cli/workspace/` for `geosave create` |

## Architecture

- Extend native xarray and GeoPandas objects through `.gs` and `.stac`.
  Concrete accessors own variant behaviour. Share only identical behaviour.
- Keep Dask arrays lazy. Make pixel reads, reprojection, resampling and dtype
  changes explicit. Preserve CRS, transform, nodata, dtype and band identity
  across [round trips](docs/concepts/metadata.md).
- `import geosave as gs` exposes data management. Group specialized operations
  under `gs.io`, `gs.stac`, `gs.products`, `gs.features` and `gs.attrs`. Load STAC,
  products, features and Explorer lazily. Only public namespaces define `__all__`
  for the API docs.
- Import internally from the defining module. Use public class paths in
  configs so [releases](docs/guides/release.md) survive module moves.
- Keep `geodata` independent of ML. Import torch lazily for tensor operations.
  Keep `ml/pipeline/` framework-independent. PyTorch inference belongs in
  `ml/torch/pipelines/` and must stay independent of Lightning and training tasks.
  Within `ml.torch`, models may import only from `ml.torch.models`.
  Keep Lightning out of models.
  See [layering tests](tests/test_layering.py) and [registration tests](tests/geodata/test_register.py).

## Data flow

- [Publish](docs/guides/catalogs.md) dated rasters with `.gs.publish_items`
  → `gs.stac.create_catalog` → `.stac.to_geoparquet`.
- [Train](docs/guides/train.md) with LightningCLI → DataModule and Dataset
  → LightningModule with Model → `AutoPipeline.from_training(module, datamodule)`.
- [Predict](docs/guides/pipeline.md) with `pipeline(rasters=rasters)`
  or `pipeline(region=region)` to fetch missing products. Both return
  the task output. Call `output.publish(...)` to save it.
  Pass execution settings directly to the pipeline. Scheduling, monitoring
  and retries belong in the calling application.
- Dense prediction runs temporal groups → chips → model → merged outputs
  per group → temporal stacking → task-specific output.

## Coding and tests

- Work in meaningful batches. Verify at natural checkpoints, when
  the result informs the next decision, or when the task is complete.
- Reuse context and keep tool output focused on what you need.
- Start from a real caller. Try the dependency on a real object before
  adding a helper, fallback or abstraction. Return native objects or plain values.
- When simplifying, sketch the shortest algorithm from the caller's inputs
  to the required output in pseudocode. Question which steps, branches and
  APIs the workflow needs. Existing code and tests can encode old assumptions.
  If a pass only moves complexity between helpers, stop and revisit those
  assumptions. Discuss contract changes before dropping supported behaviour.
- Follow each framework's documented conventions and lifecycle. Discuss
  exceptions before implementing them.
- Keep the main flow easy to follow. Allow repetition when a shared helper
  would hide what each step does.
- Add special handling only for a concrete failure or a documented requirement.
  Keep it in the component that owns the behaviour. Treat documented limits
  of dependencies and file formats as expected behaviour unless they break
  a GeoSave guarantee.
- Separate logical steps with blank lines, including in examples.
  Write loops out when a comprehension would need more than one `for`.
- Use Google-style docstrings for public APIs. See
  [open_raster_tree](src/geosave/geodata/io/openers.py#L283).
- Use temporary checks while exploring a design. Add a permanent test
  only when it protects a settled contract that existing tests miss.
  Test observable behaviour with small real inputs, including round trips,
  laziness and import boundaries where relevant.


## Tests

- Batch related changes before verification. Run only affected tests
  once the implementation is complete. Run the full suite only when
  explicitly requested.
- During debugging, rerun only the failing test.
- Skip tests for discussion, review and non-functional edits.

## Commands

```bash
uv sync
uv run pytest [path]  # Slow and integration tests need -m slow or -m integration
uv run ruff check . && uv run ruff format .
uv run basedpyright <paths>
uv run zensical build
```
