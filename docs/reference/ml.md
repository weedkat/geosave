# Pipelines and outputs

| Operation | Public interface |
| --- | --- |
| Load trained weights and settings | [`AutoPipeline.from_pretrained`](#geosave.ml.AutoPipeline.from_pretrained) |
| Pair a trained network with a DataModule | [`AutoPipeline.from_training`](#geosave.ml.AutoPipeline.from_training) |
| Rebuild a recipe without trained weights | [`AutoPipeline.from_config`](#geosave.ml.AutoPipeline.from_config) |
| Define a workflow | [`BasePipeline`](#geosave.ml.BasePipeline) · [`dispatch`](#geosave.ml.dispatch) · [custom inputs](../guides/develop.md#supply-application-inputs) |
| Acquire missing observations | [`RasterIngestor`](#geosave.ml.RasterIngestor) · [`RasterIngestorOutput`](#geosave.ml.RasterIngestorOutput) |
| Transform named rasters | [`RasterPreprocessor`](#geosave.ml.RasterPreprocessor) · [step order](../guides/preprocessing.md#choose-and-order-the-steps) |
| Select class thresholds | [`ThresholdCalibrator`](#geosave.ml.ThresholdCalibrator) · [validation example](#calibrate-class-thresholds) |

## Raster inputs

```python title="Equivalent calls for a built-in raster pipeline"
output = pipeline(rasters=scene, device="cpu")

data = pipeline.input_type(rasters=scene)
prepared = pipeline.prepare(data)
output = pipeline.predict(prepared, device="cpu")
```

Use the first call for [prediction](../guides/pipeline.md). The second exposes
the intermediate rasters. `@dispatch` builds the Pydantic input from named
fields or accepts a single validated object positionally. `prepare` takes
that object directly. Execution settings are keyword-only.

| Input | Preparation |
| --- | --- |
| `region=region` | Requires an ingestor. Fetch products, materialize the pending observations and preprocess. |
| `rasters=scene` | A bare Dataset or DataArray supplies the sole key `image`. |
| `rasters={"s2": scene}` | Supply named inputs directly. The pipeline skips ingestion. |

Pass exactly one input form. For [mixed sources](../guides/pipeline.md#ingestion-options),
`ingestor(region, rasters=...)` preserves supplied keys and fetches the rest.
`materialize()` returns a mapping with only new observations loaded or staged.

`pipeline.raster_sources` inspects the recipe without opening pixels.
Each source maps band names to fallback source keys or `None`. An empty
band mapping leaves the bands unspecified.

### Context sources

The model's `context` readers derive tensors from the same sample as the pixels.
A temporal reader over all inputs needs shared frame labels. For sensors with
different dates, select a named raster, for example
`gs.context.read_day_of_year(sample["optical"])`. Timeless inputs contribute no dates.

### Execution settings

| Setting | Effect |
| --- | --- |
| `device` | Where the model runs |
| `dtype` | Autocast precision. To convert pixel values set `dtype` on [`Stack`](#geosave.ml.Stack). |
| `batch_size` | Chips per call for dense models, whole temporal groups for classification |
| `staging_folder` | Newly acquired observations in `rasters.zarr`, dense merge buffers under `logits/` or `estimates/` |

## Task outputs

[Temporal grouping](../guides/training-data.md#group-observations-by-time)
matches prepared inputs across dates. Segmentation and regression merge
overlapping chips on the prepared grid before stacking dated results.
Classification uses each complete group.

| Task | Input type | Pipeline | Result |
| --- | --- | --- | --- |
| Per-pixel classes | [SegmentationInput](ml-torch.md#geosave.ml.torch.SegmentationInput) | [SegmentationPipeline](ml-torch.md#geosave.ml.torch.SegmentationPipeline) | [SegmentationOutput](#geosave.ml.SegmentationOutput) |
| Measurements | [RegressionInput](ml-torch.md#geosave.ml.torch.RegressionInput) | [RegressionPipeline](ml-torch.md#geosave.ml.torch.RegressionPipeline) | [RegressionOutput](#geosave.ml.RegressionOutput) |
| Whole groups | [ClassificationInput](ml-torch.md#geosave.ml.torch.ClassificationInput) | [ClassificationPipeline](ml-torch.md#geosave.ml.torch.ClassificationPipeline) | [ClassificationOutput](#geosave.ml.ClassificationOutput) |

### Segmentation

```python title="With a segmentation release and a dated scene"
pipeline.thresholds = {1: 0.7}
output = pipeline(rasters=scene)

catalog = output.publish("maps", confidence=True, probabilities=True)
```

| Field | Meaning | Published asset |
| --- | --- | --- |
| `logits` | Float32 scores by class, shaped `(band, y, x)` with a leading time axis for dated results | In memory or staged |
| `class_ids` | Winning IDs with the legend and nodata | `class_id` |
| `confidence` | Winning softmax probability | Optional `confidence` |
| `probabilities` | Softmax bands in class ID order | Optional `probabilities` |

#### Mask predictions

```python title="With a segmentation pipeline whose preprocessor returns image and cloud_mask"
pipeline.mask = "cloud_mask"
output = pipeline(rasters=scene)
```

[Notebook 00](../examples/00_quickstart.md#create-the-pipeline) adds
`SCLCloudMask` before band selection and keeps `cloud_mask` alongside
`image` in the preprocessing outputs. Only the image enters the model.
The pipeline applies the mask after merging chips for each temporal group.

| Pixel | Logits, probabilities and confidence | Class ID | Threshold calibration |
| --- | --- | --- | --- |
| Mask is true | NaN | Nodata | Ignored |
| Clear, below the winning class cutoff | Retained | Nodata | Included for valid targets |
| Clear, at or above the cutoff | Retained | Winning ID | Included for valid targets |

Each mask must be a boolean layer on the prediction grid for that group.
Set `pipeline.mask = ["clouds", "snow"]` to withhold pixels flagged by
**either** layer. The pipeline applies only the named masks present in the
prepared rasters. If none are present, it skips masking. Use
`pipeline.mask = None` to disable masking even when masks are present.
Preprocessing steps still require their source bands, including SCL for
`SCLCloudMask`.
Setting `pipeline.thresholds = None` disables only the confidence cutoff.

You can also pass `mask` to `SegmentationPipeline` or configure it in the
[supervised DataModule](../guides/preprocessing.md#identify-cloudy-observations).
The DataModule forwards it to the pipeline. Training and validation still
use the target labels.

#### Filter class IDs by confidence

Set `pipeline.thresholds` **before prediction**. A scalar applies to every
class. A mapping overrides selected class IDs, with 0.5 for omitted classes.
The default is 0.5. Use `None` to keep every valid winner.

| Example pixel | Water | Trees | Grass |
| --- | ---: | ---: | ---: |
| Probability | 0.15 | **0.45** | 0.40 |
| Minimum for this example | 0.50 | **0.60** | 0.30 |

Trees win, then fail their cutoff. The class ID becomes **nodata**.
Grass cannot replace the winner. Equality passes. Filtering affects only
class IDs and their published map. [Notebook 04](../examples/04_pipeline.md#build-a-forest-pipeline)
uses a separate rule on the tree probability.

### Calibrate class thresholds

```python title="With validation images and aligned integer targets"
from geosave.ml import ThresholdCalibrator

calibrator = ThresholdCalibrator()
for image, target in validation_pairs:
    output = pipeline(rasters=image)
    calibrator.update(output, target)

pipeline.thresholds = calibrator.compute()
pipeline.save_pretrained("calibrated")
```

Use the same class IDs, grid and nodata as the predictions. Each update
counts unfiltered winners, ignoring nodata targets and masked predictions.
The calibrator maximizes each class's pooled validation IoU. Withheld correct predictions count as
false negatives. The weights and probabilities stay unchanged.

The default grid has 101 cutoffs from 0 to 1. Ties select the lowest
cutoff. Classes absent from the reference labels receive 0.5.
Inspect [`scores`](#geosave.ml.ThresholdCalibrator.scores) by class and cutoff.
The [saved pipeline](../guides/release.md) retains the selected values.
Rebuilding from the DataModule starts with its own settings.
[Notebook 00](../examples/00_quickstart.md#calibrate-class-thresholds) shows label remapping and scene iteration.

### Regression

```python title="With a regression release configured for height"
output = pipeline(rasters=scene)
height = output.estimates["height"]

catalog = output.publish("height-maps")
```

Each channel becomes a float32 Dataset variable in `variables` order, with
dimensions `(y, x)` or `(time, y, x)`. Units describe values without converting
them. Publication writes one COG per variable and observation. Both dense
tasks return a [STAC catalog](../guides/catalogs.md#publish-a-pipeline-prediction).
Choose an `id_template` that distinguishes multiple groups on the same day.

### Classification

```python title="With a classification release"
output = pipeline(rasters=scene)
print(output.classifications[["class_name", "confidence"]])

path = output.publish("areas.parquet")
```

One GeoDataFrame row per group contains the full grid footprint in its CRS,
`class_id`, `class_name` and `confidence`. Dated groups include `start_datetime`
and `end_datetime`. Publication returns the GeoParquet path.

## Classes and calls

::: geosave.ml
    options:
      show_root_heading: false
      show_submodules: false
      filters: ["!^_", "!^model_config$", "^__call__$"]
