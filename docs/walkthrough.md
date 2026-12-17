# Trace a GeoSave workflow

Use this page when following a call from a guide into a checkout, or
when giving an AI agent a small reproducible task. The [Markdown index](llms.txt)
links directly to the guides. The [API reference](reference/index.md)
renders signatures and docstrings from the source.

## Start from a working example

Run `uv sync` in the repository root. Pick the smallest example that
exercises your question. These commands use the files in
[`docs/assets/`](assets/README.md) and write into temporary folders.

- [First map](get-started/quickstart.md) writes one `ndvi` band.
  Expect shape `(337, 267)` and mean `0.404`.
- [Publish a catalog](guides/catalogs.md) writes four optical bands
  and the derived `ndvi_20m` asset, then opens them through the catalog.
- [Train and reload a pipeline](guides/train.md#train-on-the-sample-pair)
  produces class IDs of shape `(1, 256, 256)`. The grid comes from the
  input image and the legend from the target.

```bash
uv run python scripts/check_doc_examples.py get-started/quickstart.md
uv run python scripts/check_doc_examples.py guides/catalogs.md
uv run python scripts/check_doc_examples.py guides/train.md
```

The checker runs the plain Python blocks on each page in order. A titled
block states its own prerequisites and is skipped. To keep outputs, run the
guide yourself in a new folder with the same sample files. Check the
[notebook prerequisites](examples.md) before starting downloads or training.

## Follow a public name

In a checkout, start at [`src/geosave/__init__.py`](https://github.com/weedkat/geosave/blob/main/src/geosave/__init__.py).
Look for the public name in `__all__`, then follow its import or `_LAZY`
entry. For `obj.gs` and `obj.stac`, match the type of `obj` to the
[registration](https://github.com/weedkat/geosave/blob/main/src/geosave/geodata/register.py).
For example, `scene.gs` and `scene["red"].gs` use different classes.

```python
import geosave as gs

scene = gs.open_raster("sample-scene.tif")

print(type(scene.gs).__name__, type(scene["red"].gs).__name__)
print(gs.features.ndvi.__module__)
```

```text
GeoDataset GeoDataArray
geosave.geodata.raster.features.spectral_indices
```

Use the public import in user code. The module path above tells you which
source file to read. In an installed environment, `help(gs.features.ndvi)`
shows the local signature and argument descriptions.

## Trace the first map

The paths below are relative to [`src/geosave/`](https://github.com/weedkat/geosave/tree/main/src/geosave).

1. **Open** — `geodata/io/openers.py` chooses a reader by suffix.
   `geodata/raster/io/geotiff.py` opens the TIFF as a Dataset. Check band
   names and `scene.gs.geobox` before reading pixels.
2. **Calculate** — `geodata/raster/features/spectral_indices.py` selects
   red and near-infrared, decodes their packing and computes a ratio
   lazily. Inspect `geodata/raster/transform/packing.py` if missing pixels
   or units look wrong.
3. **Write and verify** — `ndvi.gs.to_cog()` computes
   the write by default. Reopen it and compare grid, coordinates and
   values as in [First map](get-started/quickstart.md#save-and-reopen).

Check the [index calculations](https://github.com/weedkat/geosave/blob/main/tests/geodata/raster/features/test_spectral_indices.py)
and [file round trips](https://github.com/weedkat/geosave/blob/main/tests/geodata/raster/io/test_round_trip.py).

```bash
uv run pytest tests/geodata/raster/features/test_spectral_indices.py tests/geodata/raster/io/test_round_trip.py
```

## Trace training into prediction

Start with the [sample pair](guides/train.md#train-on-the-sample-pair).
The name `image` connects the table column, preprocessing target, stacked
model argument and supplied raster in this example. Trace it in this order.

| Where to read under `src/geosave/` | What crosses the boundary |
| --- | --- |
| `ml/torch/tasks/segmentation/supervised/dataset.py` | The training row supplies image paths and a separate target. Check grid alignment, band order and class IDs. |
| `ml/torch/tasks/segmentation/supervised/datamodule.py` | The DataModule builds the preprocessor and stores the release settings. |
| `ml/pipeline/base.py` and `ml/pipeline/typing.py` | `AutoPipeline.from_training(module, data)` pairs those stages with the trained model. Dispatch validates named inputs with the pipeline’s Pydantic schema. |
| `ml/pipeline/ingestion/` and `ml/pipeline/preprocessing/` | In this example `MaskAndScale` decodes stored values during preprocessing. `Stack` assembles the four channels. Check the named rasters after each stage. |
| `ml/torch/pipelines/` | `prepare()` acquires a region or uses supplied rasters and runs preprocessing. For segmentation, `predict()` batches chips and merges logits per temporal group. Read `output.class_ids` for the winning classes. Call `output.publish("maps")` for a dated map catalog. |

The [parity test](https://github.com/weedkat/geosave/blob/main/tests/ml/torch/tasks/segmentation/supervised/test_parity.py)
compares pixels and context for each chip before and after release.
The [workspace test](https://github.com/weedkat/geosave/blob/main/tests/cli/test_create.py)
uses the [supervised configuration](examples/supervised.yaml) with a small CPU model.

```bash
uv run pytest tests/ml/torch/tasks/segmentation/supervised/test_parity.py
uv run pytest -m slow tests/cli/test_create.py
```

## Give an agent a concrete task

> Use this checkout’s First map example and the supplied sample TIFF.
> Find where nodata is handled before the NDVI calculation. Verify that
> the output stays lazy until the mean is computed and that the reopened
> GeoTIFF has the same values and grid. Report the public calls, source
> files, commands run and any steps that needed external data.

For changes to the library, see [contributing](contributing.md) and the
[repository instructions](https://github.com/weedkat/geosave/blob/main/CLAUDE.md).
