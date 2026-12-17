# Predict with a pipeline

```python title="With a regional release and a GeoRegion"
from geosave.ml import AutoPipeline

pipeline = AutoPipeline.from_pretrained("landcover-s2")
print(pipeline)

output = pipeline(region=region)
```

A [release](release.md) defines the inputs and the result. For built-in raster
pipelines, choose **one** input. GeoSave validates the named fields before
requesting imagery. Use `inspect.signature(pipeline)` to see the available options.

| Starting point | Call |
| --- | --- |
| Area and dates, with products configured | `pipeline(region=region)` |
| A raster for the single source named `image` | `pipeline(rasters=scene)` |
| Multiple sources or a different name | `pipeline(rasters={"s2": optical, "s1": radar})` |

## Inspect the inputs and reuse the model

```python title="With a built-in raster pipeline"
print(pipeline.raster_sources)
print(pipeline.model.in_keys)
```

`raster_sources` describes the observations you supply. The model keys
describe the tensors it receives **after** [preprocessing](preprocessing.md).
Check the release for units and channel order before [reusing the model](release.md#save-and-load-a-model).

## Predict over a region

```python title="With the supervised workspace release and network access"
import geosave as gs

region = gs.GeoRegion.from_bbox(
    (-121.82, 38.52, -121.79, 38.55), timespan="2025-06"
)
output = pipeline(region=region)
```

The configured products acquire observations for the bounding box and dates.
For a release without products, supply your own data.

## Use imagery you already have

```python title="With sample-pipeline/ and sample-scene.tif from the offline guides"
import geosave as gs
from geosave.ml import AutoPipeline

pipeline = AutoPipeline.from_pretrained("sample-pipeline")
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

```python title="With a dated raster prediction"
catalog = output.publish("maps/june")
print(catalog["id"].tolist())
```

Raster predictions produce a [STAC catalog](catalogs.md#publish-a-pipeline-prediction).
For classified footprints, use `output.publish("areas.parquet")`.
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

```python title="With a regional release and a local elevation raster"
observations = pipeline.ingestor(region, rasters={"dem": elevation})
output = pipeline(rasters=observations.materialize())
```

To combine local and regional data, call the ingestor first. It fetches only
missing products. To inspect the [prepared inputs](../reference/ml.md#raster-inputs),
follow [notebook 04](../examples/04_pipeline.md#follow-the-data).
