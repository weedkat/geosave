# Pipelines and outputs

| Operation | Public interface |
| --- | --- |
| Load trained weights and settings | [`AutoPipeline.from_pretrained`](#geosave.ml.AutoPipeline.from_pretrained) |
| Pair a trained network with a DataModule | [`AutoPipeline.from_training`](#geosave.ml.AutoPipeline.from_training) |
| Rebuild a recipe without trained weights | [`AutoPipeline.from_config`](#geosave.ml.AutoPipeline.from_config) |
| Define a workflow | [`BasePipeline`](#geosave.ml.BasePipeline) · [custom inputs](../guides/develop.md#supply-application-inputs) |
| Obtain named observations | [`pipeline.ingest(data=data)`](../guides/pipeline.md#ingestion-options) |
| Transform named rasters | [`preprocess_rasters`](#geosave.ml.preprocess_rasters) · [`Rename`](#geosave.ml.Rename) · [step order](../guides/preprocessing.md#choose-and-order-the-steps) |
| Select class thresholds | [`ThresholdCalibrator`](tasks.md#geosave.ml.torch.tasks.segmentation.ThresholdCalibrator) · [validation example](#calibrate-class-thresholds) |

## Raster inputs

```python title="Equivalent calls for a built-in raster pipeline"
output = pipeline(rasters=scene, device="cpu")

data = pipeline.input_type(rasters=scene)
rasters = pipeline.ingest(data=data)
prepared = pipeline.preprocess(rasters=rasters)
output = pipeline.predict(rasters=prepared, device="cpu")
```

Use the first call for [prediction](../guides/pipeline.md). The second exposes
the intermediate rasters. The pipeline constructs its Pydantic input from
keyword arguments. To inspect ingestion separately, pass the validated input
to `ingest` through its `data` keyword.

| Input | Preparation |
| --- | --- |
| `region=region` | Use the region's extent and dates unchanged. |
| `bbox=bounds, timespan="2025-06"` | Interpret a WGS84 tuple or preserve the CRS of an ODC bounding box. |
| `place=name, timespan="2025-06"` | Search for a single area boundary by name. |
| `rasters=scene` | Bind the Dataset or DataArray to the single known source. |
| `rasters={"s2": scene}` | Supply named inputs directly. The pipeline skips product acquisition. |

Choose one of `region`, `bbox`, `place` or `rasters`. Only `bbox` and `place`
accept an optional `timespan`. For the first three forms, `data.to_region()`
[resolves the area and dates](../guides/pipeline.md#predict-over-a-region).
For these regional inputs the pipeline loads all configured products.
For supplied observations, `ingest` preserves a named mapping or binds a
single raster to its [source key](../guides/pipeline.md#inspect-the-inputs-and-reuse-the-model)
without reading raster values. For [mixed sources](../guides/pipeline.md#ingestion-options),
load individual products with `pipeline.products[name].load(region)` and
pass the complete mapping through `rasters=`.

Each step reads its configured source directly. A missing source or band
raises `KeyError`, even when another Dataset contains the same band.

### Context sources

Each model input carries its own grid and dates. Read `optical.day_of_year`
and `radar.day_of_year` separately when sensors observe different dates.

Use `image.centroid` for latitude and longitude in degrees. For dated
images, `image.time` holds nanoseconds since the Unix epoch. Timeless inputs
have `image.time is None`.

### Execution settings

| Setting | Effect |
| --- | --- |
| `device` | Where the model runs |
| `dtype` | Autocast precision. Pixels always reach the model as float32. |
| `batch_size` | Chips per call for dense models, whole temporal groups for classification |
| `staging_folder` | Newly acquired observations in `rasters.zarr`, dense merge buffers under `logits/` or `estimates/` |

## Task outputs

| Task | Input type | Pipeline | Result |
| --- | --- | --- | --- |
| Per-pixel classes | [SegmentationInput](ml-torch.md#geosave.ml.torch.SegmentationInput) | [SegmentationPipeline](ml-torch.md#geosave.ml.torch.SegmentationPipeline) | [SegmentationOutput](ml-torch.md#geosave.ml.torch.SegmentationOutput) |
| Measurements | [RegressionInput](ml-torch.md#geosave.ml.torch.RegressionInput) | [RegressionPipeline](ml-torch.md#geosave.ml.torch.RegressionPipeline) | [RegressionOutput](ml-torch.md#geosave.ml.torch.RegressionOutput) |
| Whole groups | [ClassificationInput](ml-torch.md#geosave.ml.torch.ClassificationInput) | [ClassificationPipeline](ml-torch.md#geosave.ml.torch.ClassificationPipeline) | [ClassificationOutput](ml-torch.md#geosave.ml.torch.ClassificationOutput) |

### Segmentation

```python title="With a segmentation release and a dated scene"
pipeline.thresholds = {1: 0.7}
output = pipeline(rasters=scene)

output.class_ids.gs.to_cog("landcover.tif")
```

| Field | Meaning |
| --- | --- |
| `logits` | Float32 scores by class, shaped `(band, y, x)` with a leading time axis for dated results |
| `class_ids` | Winning IDs with the legend and nodata |
| `confidence` | Winning softmax probability |
| `probabilities` | Softmax bands in class ID order |

Each field is a DataArray. Select one observation before writing a series
to a [Cloud Optimized GeoTIFF](../guides/read-write.md).

#### Mask predictions

```python title="With a segmentation pipeline that prepares image and cloud_mask"
pipeline.mask = "cloud_mask"
output = pipeline(rasters=scene)
```

[Notebook 00](../examples/00_quickstart.md#create-the-pipeline) adds
`SelectBand` and `SCLCloudMask` before selecting reflectance bands and keeps `cloud_mask` alongside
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

```python title="With merged NumPy logits and aligned integer targets"
from geosave.ml.torch.tasks.segmentation import ThresholdCalibrator, iou

calibrator = ThresholdCalibrator(num_classes=9, ignore_index=255)
for logits, target in validation_scenes:
    calibrator.update(logits, target)

pipeline.thresholds = calibrator.compute(metric=iou)
pipeline.save_pretrained("calibrated")
```

Pass one scene or non-overlapping block at a time with logits shaped
`(C, H, W)` and targets shaped `(H, W)`. Merge overlapping chips first.
Each update counts true positives, false positives and false negatives for
each class and cutoff. Ignored targets and non-finite confidence are excluded.

Use `compute(metric=f1)` with `f1` from the same module to score the same
counts with F1. IoU and F1 rank cutoffs identically. The default grid has
101 cutoffs from 0 to 1. Ties select the lowest cutoff. Classes absent
from the reference labels receive 0.5.
The [saved pipeline](../guides/release.md) retains the selected values.
Rebuilding from the DataModule starts with its own settings.

### Regression

```python title="With a regression release configured for height"
output = pipeline(rasters=scene)
height = output.estimates["height"]

catalog = output.to_stac_catalog("height-maps")
```

Each channel becomes a float32 Dataset variable in `variables` order, with
dimensions `(y, x)` or `(time, y, x)`. Units describe values without converting
them. For a dated prediction, `output.to_stac_catalog` writes one COG per
variable and observation, then saves and returns a
[STAC catalog](../guides/catalogs.md#publish-a-pipeline-prediction).

### Classification

```python title="With a classification release"
output = pipeline(rasters=scene)
print(output.classifications[["class_name", "confidence"]])

path = output.to_geoparquet("areas.parquet")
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
