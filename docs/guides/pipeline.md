# Predict with a pipeline

```python title="With a regional release and a GeoRegion"
from geosave.ml.torch import SegmentationPipeline

pipeline = SegmentationPipeline.from_pretrained("landcover-s2")
print(pipeline)

output = pipeline(region=region)
```

Use the concrete pipeline class for editor suggestions and the task’s return type.
Use `AutoPipeline.from_pretrained` when the task is determined at runtime.

A [release](release.md) defines the inputs and the result. For built-in raster
pipelines, choose **one** input. GeoSave validates the named fields before
requesting imagery. Use `inspect.signature(pipeline)` to see the available options.

| Starting point | Call |
| --- | --- |
| Existing area and dates | `pipeline(region=region)` |
| Bounding box | `pipeline(bbox=(-121.82, 38.52, -121.79, 38.55), timespan="2025-06")` |
| Place with a unique boundary | `pipeline(place="Davis, California", timespan="2025-06")` |
| One known raster source | `pipeline(rasters=scene)` |
| Explicit source names | `pipeline(rasters={"s2": optical, "s1": radar})` |

## Inspect the inputs and reuse the model

```python title="With a built-in raster pipeline"
print(pipeline.source_keys)
print(list(pipeline.products))
print(pipeline.preprocessing)
print(pipeline.model.in_keys)
print(pipeline.model.required_in_keys)
```

The built-in DataModules save `raster_columns` as `source_keys`. These are the
names **before preprocessing**. When building a pipeline directly, you can
set `source_keys` or let the configured product names supply them.

For example, a pipeline with `source_keys=["s2"]` accepts `pipeline(rasters=scene)`.
Ingestion names the raster `s2`. A [preprocessing step](preprocessing.md)
can rename it to `image` for the model. If the pipeline has no declared
sources, products or preprocessing, it uses the model's pixel input names.
When the source is ambiguous, supply a mapping such as `rasters={"s2": scene}`.

Prediction checks the prepared raster names against `model.required_in_keys`.
Each chip or group becomes a batch of named GeoTensors with its own grids
and dates. Extra rasters such as cloud masks stay out of the model call.

Check the release for units and channel order before [reusing the model](release.md#save-and-load-a-model).

## Predict over a region

Regional prediction requires a release with products configured. Supply a
WGS84 tuple in `(west, south, east, north)` order or an ODC `BoundingBox`
with its own CRS.

```python title="With the supervised workspace release and network access"
output = pipeline(bbox=(-121.82, 38.52, -121.79, 38.55), timespan="2025-06")
```

To inspect the region before acquiring imagery, construct the task input.
Segmentation, regression and classification inputs all support `to_region()`.

```python
from geosave.ml.torch import SegmentationInput

data = SegmentationInput(
    bbox=(-121.82, 38.52, -121.79, 38.55), timespan="2025-06"
)
region = data.to_region()
print(region.extent, region.timespan)
```

Reuse the resolved area with `pipeline(region=region)`. Only `bbox` and `place` accept
`timespan`. To change an existing region's dates, use `region.set_time("2025-07")`.

For `place`, the lookup happens when you call `to_region()` or request regional
prediction. The search must return exactly one polygon or multipolygon.
If several places match, [inspect the results](find-imagery.md#change-the-area-or-dates)
and pass the selected row's `.gs.region`. For a point, specify a bounding box
around the area you want to predict.

## Use imagery you already have

```python title="With sample-pipeline/ and sample-scene.tif from the offline guides"
import geosave as gs
from geosave.ml.torch import SegmentationPipeline

pipeline = SegmentationPipeline.from_pretrained("sample-pipeline")
scene = gs.open_raster("sample-scene.tif")

output = pipeline(rasters=scene, device="cpu")
```

The [CPU example](train.md#train-on-the-sample-pair) expects the four bands
in the [first map image](../assets/sample-scene.tif). Supplied rasters skip
acquisition and go through the saved preprocessing steps.

## Inspect the result

| Goal | Read | Reference |
| --- | --- | --- |
| Map a class at each pixel | `output.class_ids` | [Segmentation](../reference/ml.md#segmentation) |
| Read a quantity such as height | `output.estimates["height"]` | [Regression](../reference/ml.md#regression) |
| Inspect classified footprints | `output.classifications` | [Classification](../reference/ml.md#classification) |

```python title="Inspect a segmentation result in Jupyter"
output.class_ids.gs.explore()
```

[See saved results](../examples/00_quickstart.md#reload-and-predict-on-a-held-out-tile)
or [serve a map](explore.md#serve-a-map-for-your-team).

## Publish the result

```python title="With a single segmentation map"
output.class_ids.gs.to_cog("landcover.tif")
```

A Cloud Optimized GeoTIFF holds one observation. For a series, select
the observation you want first, for example `output.class_ids.isel(time=0)`.
Save the winning probabilities separately with `output.confidence.gs.to_cog(...)`.

For regression, `output.to_stac_catalog("maps/june")` writes dated COGs and
returns a [STAC catalog](catalogs.md#publish-a-pipeline-prediction).
For classification, `output.to_geoparquet("areas.parquet")` writes the footprints.
See [publication options by task](../reference/ml.md#task-outputs).

## Control memory use

```python title="With a regional pipeline and a fresh staging folder"
output = pipeline(region=region, batch_size=2, staging_folder="staging/june")
```

Reduce `batch_size` to fit fewer chips or whole groups on the device.
Staging stores intermediate arrays on disk. Keep the folder until you finish
computing or publishing the result. [Execution settings](../reference/ml.md#execution-settings)
describe what each pipeline stores.

## Ingestion options

To inspect the raw observations, pass a validated input to `ingest`.
For a region, the pipeline loads every configured product into memory.
Pass a fresh `staging_folder` to reopen these observations lazily from Zarr.

```python title="With a regional release and a GeoRegion"
data = pipeline.input_type(region=region)
rasters = pipeline.ingest(data=data)
prepared = pipeline.preprocess(rasters=rasters)
output = pipeline.predict(rasters=prepared)
```

For local inputs, `ingest` checks required source names and skips product
loading and raw staging. The same preprocessing steps run in both cases.

For a mix of local and regional observations, load only the products you need
and supply the complete mapping. The pipeline leaves acquisition and staging
of those observations to you.

```python title="With an image product and a local elevation raster"
image = pipeline.products["image"].load(region)
output = pipeline(rasters={"image": image, "dem": elevation})
```

To inspect the [prepared inputs](../reference/ml.md#raster-inputs),
follow [notebook 04](../examples/04_pipeline.md#follow-the-data).
