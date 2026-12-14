# Predict with a pipeline

Install the [`ml` extra](../get-started/install.md#extras) and load a
[pipeline release](release.md) with `Pipeline.from_pretrained`. Pass the
directory containing **both** `config.json` and `model/`. The names below
refer to local directories created in [Train](train.md).

| Starting point | Supply | Example |
| --- | --- | --- |
| `sample-pipeline/` from [one CPU batch](train.md#train-on-the-sample-pair) | A local Dataset with `red`, `green`, `blue`, `nir` | [Run on the first map image](#use-imagery-you-already-have) |
| `landcover-s2/` from the [training workspace](train.md#predict-and-release) | A region and dates, or a matching local Sentinel-2 Dataset | [Predict over a region](#predict-over-a-region) |
| `area-classifier/` from [image classification](train.md#train-an-image-classifier) | Aligned radar and optical Datasets | [Classify a pair](train.md#train-an-image-classifier) |
| A release from someone else | The source names, bands and units it expects | [Inspect the inputs](#inspect-the-inputs-and-reuse-the-model) |

The pipeline takes [`PipelineData`](../reference/ml.md) and returns it with
the prediction attached. Save or publish the result separately. If you
schedule runs, monitor prediction and publication as separate steps in
your script so you can tell which step failed.

| Task | `result.prediction` | One result per |
| --- | --- | --- |
| Segmentation | Dataset with `class_id` | Pixel |
| Regression | Dataset with a named band per quantity | Pixel |
| Image classification | GeoDataFrame with `class_id`, `class_name`, `confidence` and a footprint polygon | Temporal sample |
| [Object detection](models.md#use-a-detector-in-a-model-chain) | GeoDataFrame with `class_id`, `class_name`, `score` and a box polygon | Detected object |

Vector predictions use the prepared grid's CRS and carry `start_datetime`
and `end_datetime` for dated inputs. Use `result.prediction.gs.to_geoparquet(path)`
to write them. `CogPublisher` accepts raster predictions only.

## Use imagery you already have

Put [sample-scene.tif](../assets/sample-scene.tif) beside `sample-pipeline/`.
This is the same image used in [First map](../get-started/quickstart.md).
The saved preprocessor selects and decodes the four bands. Supply the original
Dataset under the source name `image`.

```python title="After training on the sample pair"
import geosave as gs
from geosave.ml import Pipeline, PipelineData

pipeline = Pipeline.from_pretrained("sample-pipeline")
scene = gs.open_raster("sample-scene.tif")

result = pipeline(PipelineData(rasters={"image": scene}), device="cpu")
class_ids = result.prediction["class_id"]

assert class_ids.gs.geobox == scene.gs.geobox
print(class_ids.dims, class_ids.shape)
```

```text
('time', 'y', 'x') (1, 337, 267)
```

The pipeline merges chips back to the full image, including the partial
chips at the right and bottom edges. One training step often predicts the
same class everywhere. Use this example to check the grid and dimensions.

For the **workspace release**, use its own band names and a held-out scene.
Supplying a source by name skips the download for that source. The rest of
the pipeline still runs.

```python title="From the landcover workspace after training"
import geosave as gs
from geosave.ml import Pipeline, PipelineData

pipeline = Pipeline.from_pretrained("landcover-s2")
image = gs.open_raster("data/test/scene_d.tif")
assert {"B02", "B03", "B04", "B08"}.issubset(image.data_vars)

result = pipeline(PipelineData(rasters={"image": image}))
class_ids = result.prediction["class_id"]
print(class_ids.gs.flags.class_map)
```

```text
{0: 'background', 1: 'target'}
```

## Predict over a region

The workspace release includes a Sentinel-2 product that can fetch
imagery from Microsoft Planetary Computer. Give it a bounding box in
longitude and latitude (west, south, east, north) and a date range.

```python title="With landcover-s2 and network access to the imagery provider"
import geosave as gs
from geosave.ml import Pipeline, PipelineData

pipeline = Pipeline.from_pretrained("landcover-s2")
region = gs.GeoRegion.from_bbox((-121.82, 38.52, -121.79, 38.55), timespan="2025-06")

result = pipeline(PipelineData(metadata={"region": region}))
class_ids = result.prediction["class_id"]

print(class_ids.time.values)
class_ids.gs.explore()
```

Each time label identifies one [temporal sample](training-data.md#sample-time-series).
The default daily sampling keeps one observation per available day.
See [Explore](explore.md) to view or share the map.

For several inputs, pass both `rasters` and `metadata` to `PipelineData`.
Each missing source needs a configured product and a region. A release
without an ingestor needs all source rasters supplied by the caller.

### Publish the result

If the release includes a `CogPublisher`, call it separately with a
destination to save the maps and build a catalog.

```python title="After the region prediction, with a CogPublisher"
published = pipeline.publisher(result, destination="maps/june")

catalog = published.metadata["catalog"]
catalog["id"].tolist()
```

The publisher writes one COG per prediction variable and one STAC Item per
sample. Set [`id_template`](catalogs.md#publish-a-pipeline-prediction)
for several samples on the same day. Each run writes to a fresh asset
folder, so [replacing a catalog](catalogs.md#replace-a-catalog) preserves
the previous maps.
[Publish data as STAC](catalogs.md) shows how to reopen
`maps/june/catalog.parquet` and load the maps. You can also
[serve the prediction](explore.md#serve-a-map-for-your-team) directly with
`class_ids.gs.explore().serve()`.

## Inspect the inputs and reuse the model

Each product lists the bands it acquires. The preprocessing steps determine the
values and channel order the model sees. The predictor specifies how to
sample dates, cut chips and interpret the output.

```python title="Replace landcover-s2 with your segmentation release"
from geosave.ml import Pipeline

pipeline = Pipeline.from_pretrained("landcover-s2")

if pipeline.ingestor is not None:
    for name, product in pipeline.ingestor.products.items():
        print(name, type(product).__name__, product.bands)

for step in pipeline.preprocessor.steps:
    print(type(step).__name__, vars(step))

print(pipeline.predictor.sampling, pipeline.predictor.chipping)
print(pipeline.predictor.class_map)

model = pipeline.model
model.eval()

print(model.inputs)
print(model.pixel_inputs, tuple(model.context_inputs))
```

In the workspace release, `Sentinel2L2A` supplies the raw `image` raster.
The preprocessor selects four bands with `SelectBands`, converts them to
reflectance with `MaskAndScale` and stacks them for the model with `Stack`.
Match the names from `ingestor.products` to the keys in `PipelineData.rasters`.
The [preprocessing steps](#preprocessing-steps) can combine several
sources under a different model input name.

For a [ModelChain](models.md), `inputs` gives the argument names and type
hints. `pixel_inputs` names the rasters supplying pixels. `context_inputs`
maps each spatial or temporal feature name to a function that derives it
from the chip's grid or dates. For example, `PrithviTL` uses `centroid`, `year`
and `day_of_year`. `ClayTL` uses `centroid`, `week` and `hour`.

The model returns class logits per pixel for segmentation, logits per
sample for classification, or estimates per pixel for regression. When
you call it directly, your application handles preprocessing and
postprocessing, including any chipping and merging for dense outputs.

### Control memory use

Pass run settings to the pipeline when you call it. Lower `batch_size`
to fit fewer chips on the device at once. For classification it counts
whole samples, so each image or series must fit in memory. For a large region, use a fresh
`staging_folder` to store intermediate arrays on disk.

```python title="With the workspace release and region above"
result = pipeline(
    PipelineData(metadata={"region": region}),
    batch_size=2,
    staging_folder="staging/june",
)
```

The pipeline normally loads newly acquired raw Datasets into memory.
With staging it writes them to `rasters.zarr` and reopens them lazily
before deriving flags, decoding or combining observations.
Supplied rasters skip this staging step. The dense predictors accumulate
overlapping chip outputs under `logits/` for segmentation and `estimates/`
for regression before converting them to the final prediction.

## Fill nodata from other dates

For a monthly image, use the first complete observation at each pixel.
Decode stored fill values before [combining dates](prepare-imagery.md#composites-over-time).

```python
import geosave as gs
from geosave.ml import Composite, Ingestor, MaskAndScale, Preprocessor, SelectBands

bands = ["B02", "B03", "B04", "B08"]
image = gs.products.Sentinel2L2A(bands=bands, filter="eo:cloud_cover <= 10")
ingestor = Ingestor(products={"image": image})

recipe = Preprocessor([
    SelectBands(bands, targets=["image"]),
    MaskAndScale(targets=["image"]),
    Composite("MS", "first", targets=["image"]),
])
```

| Measurements at one pixel | `first` | `last` | `median` |
| --- | ---: | ---: | ---: |
| Missing, 0.3 | 0.3 | 0.3 | 0.3 |
| 0.2, 0.4 | 0.2 | 0.4 | 0.3 |
| Missing, missing | Missing | Missing | Missing |

For multiple bands, `first` and `last` choose one complete observation per
pixel for each input. Suppose the earlier date has red 0.2 and missing NIR,
and the later date has red 0.3 and NIR 0.6. Both selectors return the later
pair (0.3, 0.6). If neither date has both bands, both outputs stay missing.
The median still uses each band's available measurements independently.
Leave `FillMissing` in preprocessing so a placeholder cannot win over an
observed value.

## Leave clouds out of the prediction

`eo:cloud_cover` measures cloud cover across the whole tile. A small area of
interest can still be cloudy. Cloudy pixels often have valid reflectance, so
nodata handling alone will keep them.

In the [training configuration](train.md), request SCL from the product
for regional inference. The training table below supplies SCL separately
in the `scl` column. When the image file includes SCL, use
`raster_columns: [image]` and omit `scl_source`. Both files must have the
same grid, dates and time bounds.

```yaml title="Under data.init_args for supervised segmentation"
raster_columns: [image, scl]
ingestor:
  products:
    image:
      class_path: geosave.geodata.products.Sentinel2L2A
      init_args: {bands: [B02, B03, B04, B08, SCL], groupby: id}
preprocessing_steps:
  - class_path: geosave.ml.SCLCloudMask
    init_args: {source: image, output: clouds, scl_source: scl}
  - class_path: geosave.ml.SelectBands
    init_args: {targets: [image], bands: [B02, B03, B04, B08]}
  - class_path: geosave.ml.MaskAndScale
    init_args: {targets: [image]}
  - class_path: geosave.ml.Stack
    init_args: {inputs: [image], output: image, dtype: float32}
invalid_mask: clouds
```

```python title="With a release trained with the mask configuration and local files"
import geosave as gs
from geosave.ml import Pipeline, PipelineData

pipeline = Pipeline.from_pretrained("landcover-s2")
sources = {
    "image": gs.open_raster("optical.tif"),
    "scl": gs.open_raster("scl.tif"),
}

prediction = pipeline(PipelineData(rasters=sources)).prediction
```

The first step adds `rasters["clouds"]`, a boolean DataArray. True marks
clouds, shadows or thin cirrus. The second step drops SCL from the model
channels. `Stack` leaves the mask under its own key. Use different output
keys for flags from different sensors. You can also supply a boolean
DataArray directly and omit the mask creation step.

The predictor samples the mask alongside a model input with matching grid,
dates and bounds. Only the image goes into the model. After merging chips,
the predictor withholds a pixel flagged in every observation of the sample.
It becomes nodata in the class ID raster or NaN in regression. The training
loss uses the target's nodata value.

### Exclude clouds from a monthly composite

Requesting a mask alone leaves cloudy observations in the monthly median.
To compute the median from clear measurements, insert this step after
`MaskAndScale` and before `Stack`. Keep any `FillMissing` step after the
composite so replacements cannot count as observations.

```yaml
- class_path: geosave.ml.Composite
  init_args:
    targets: [image]
    freq: MS
    method: median
    mask_sources: {clouds: image}
    exclude: [clouds]
```

The mapping associates each mask with its measurement raster. Only that
raster loses flagged observations. Omit `exclude` to aggregate masks
alongside the original measurements.

To exclude snow too, add `ClassMask` before selecting bands. Its `source`
must contain the SCL variable. Use
`ClassMask(source="scl", band="SCL", values=[11], output="snow")`
for the separate file above, or `source="image"` for an image containing
SCL. Unlike `SCLCloudMask`, `ClassMask` reads a single fixed key, so use
the same layout for training and prediction with this recipe. In both
cases add `snow: image` to `mask_sources` and set `exclude: [clouds, snow]`.

For example, a clear value of 0.2 and a cloudy value of 0.8 give a median
of 0.5 by default and 0.2 with `exclude: [clouds]`. A month without a usable
clear measurement has `clouds=True`. Adding `interpolation: linear` can fill
an interior gap in the image. The mask stays True so the predictor can still
withhold that pixel.

For `first` and `last`, the output mask comes from the selected date. If that
date is cloudy, `clouds` is True even when another date was clear. SCL code 0 means
unknown quality. To skip those observations, also flag code 0 with a
`ClassMask` and exclude that flag. If no observation qualifies, the
output mask stays True, including after interpolation.
With exclusions, a sum also needs at least one measurement to produce a value.

## Build a two-sensor pipeline

When developing a pipeline, you can assemble its stages in Python.
The following example uses a separate, untrained six-channel model.

```text
Sentinel-2 ─► s2 Dataset [B02, B03, B04, B08] ─┐
                                             ├─► MaskAndScale
Sentinel-1 ─► s1 Dataset [VV, VH] ────────────┘
                  ▼
       AlignGrid(s1 onto s2) ─► Composite(s2, s1, monthly)
                  ▼
       Stack(inputs=[s2, s1], output=image)
                  ▼
       {"s2": Dataset, "s1": Dataset, "image": DataArray(time, band=6, y, x)}
                  ▼
       Select image ─► iter_samples ─► chips ─► model ─► merge ─► class_id Dataset
                                                                    │
                                                publisher(result, destination=...)
                                                                    ▼
                                                              COGs + catalog
```

The six input channels below are ordered `B02, B03, B04, B08, VV, VH`.
Both products default to the same 10 m grid for this region. The
[AlignGrid step](preprocessing.md#when-to-use-aligngrid) also lets this
recipe accept radar files on another grid. It skips reprojection when
the grids agree. The monthly composite gives the two sensors matching
time labels and bounds before stacking.
The predictor uses each month as one temporal sample.

```python
import geosave as gs
from geosave.ml import (
    AlignGrid, CogPublisher, Composite, Ingestor, Pipeline, PipelineData,
    MaskAndScale, Preprocessor, SelectBands, Stack,
)
from geosave.ml.torch import ModelChain, SegmentationPredictor

model = ModelChain.from_config({
    "encoder": {
        "name": "dinov3",
        "init_args": {
            "weights": "vit_small_patch16_dinov3.lvd1689m",
            "in_channels": 6,
            "input_size": 224,
        },
    },
    "decoder": {"name": "unet"},
    "head": {"name": "segmentation", "init_args": {"num_classes": 2}},
})

s2 = gs.products.Sentinel2L2A(bands=["B02", "B03", "B04", "B08"])
s1 = gs.products.Sentinel1RTC(bands=["VV", "VH"])
ingestor = Ingestor(products={"s2": s2, "s1": s1})

recipe = Preprocessor([
    SelectBands(s2.bands, targets=["s2"]),
    SelectBands(s1.bands, targets=["s1"]),
    MaskAndScale(targets=["s2", "s1"]),
    AlignGrid(reference="s2", targets=["s1"], resampling="bilinear"),
    Composite(freq="MS", method="median", targets=["s2", "s1"]),
    Stack(inputs=["s2", "s1"], output="image", dtype="float32"),
])

predictor = SegmentationPredictor(
    {0: "background", 1: "target"},
    gs.Chipping(224, overlap=0.25, window="hann"),
    gs.Sampling("MS", missing="skip"),
    nodata=255,
)

two_sensor = Pipeline(
    model,
    predictor,
    ingestor=ingestor,
    preprocessor=recipe,
    publisher=CogPublisher(overwrite=False),
)
```

To check channel order and dimensions before running the model, run only
the ingestor and preprocessor on your local Datasets. The stages exchange
`PipelineData`, which holds the named rasters, metadata and eventual prediction.

```python title="Needs local optical and radar Datasets with the bands listed above"
data = PipelineData(rasters={
    "s2": gs.open_raster("optical.nc"),
    "s1": gs.open_raster("radar.nc"),
})

cube = ingestor(data)
prepared = two_sensor.preprocessor(cube)
image = prepared.rasters["image"]

print(image.band.values.tolist(), image.dims)
```

For two dated series with overlapping months, the output shows the six
channels in model order and the time dimension first.

```text
['B02', 'B03', 'B04', 'B08', 'VV', 'VH'] ('time', 'band', 'y', 'x')
```

## Data shapes and ownership

| Boundary | Value in the two-sensor example | What determines it |
| --- | --- | --- |
| Ingest | `{"s2": Dataset, "s1": Dataset}` | Each source key names one raster input. Each band is a variable on that sensor's grid and dates. A local raster can also be timeless. |
| Each preprocessing step | `Mapping[str, Dataset \| DataArray]` → same mapping contract | A step names the keys it updates or creates. Other rasters, such as a cloud mask, pass through. Every stage carries run metadata in `PipelineData`. |
| After `Composite` | Dated sources share monthly labels | Only months present in every dated source remain. With `interpolation`, gaps between each source's first and last acquisition are filled before finding the shared months. A static source passes through. |
| After `Stack` | The monthly `s2` and `s1` Datasets plus `image(time, band=6, y, x)` | Input order and each input's band order define the channels. The `raster(band)` coordinate identifies each channel's source. |
| Predictor sample | Mapping of the model's pixel inputs | `iter_samples` selects complete temporal samples across the model inputs. A cloud mask follows the dates of its matching input. An incomplete bucket drops the sample with `missing="skip"` or raises with `"raise"`. |
| Model call | `image(batch, 6, 224, 224)` → `logits(batch, 2, 224, 224)` | A one-bucket sample is one image. With `size` above 1 a dated input keeps `(batch, time, band, y, x)`. Spatial context is read on the chip grid. Time context needs common frame labels across the pixel inputs. |
| Prediction | Dataset containing `class_id(time, y, x)`, or `class_id(y, x)` when timeless | The predictor merges chip logits on each sample's grid and postprocesses them. [`gs.stack_samples`](training-data.md#sample-time-series) assembles the results along time on one shared grid. Regression returns named prediction variables. |
| Publication | `metadata["catalog"]` and `<destination>/catalog.parquet` | An explicit publisher call writes one dated STAC Item per sample and one COG per prediction variable. A timeless result requires a date for COG publication. |

## Ingestion options

Set `Ingestor.products` to the names and products a release can fetch.
A supplied raster always wins. A missing name requires a region.
The product's `bands` control acquisition. For supplied files, explicitly
select the model bands in preprocessing. Omit the ingestor when callers
always supply the data.

## Preprocessing steps

[Run the steps without a model](preprocessing.md#run-a-recipe-without-a-model)
to check a release's inputs. The [step guide](preprocessing.md#choose-and-order-the-steps)
covers all built-in steps, their order and their effects on the mapping.
Check [which keys change](preprocessing.md#which-keys-change) before
connecting the output to the model.

`Stack` always requires an `output`. The two-sensor recipe adds `image`
and keeps `s2` and `s1` for [later steps](preprocessing.md#reuse-inputs-across-stacks).
The predictor selects only `image` for this model. In the single-sensor
recipe, `Stack(inputs=["image"], output="image")` replaces that Dataset
with the model array.

For a model whose forward takes `optical` and `radar`, replace the final
six-channel stack with these two steps. The predictor samples both arrays
together and calls the model with the corresponding keyword arguments.

```yaml
- class_path: geosave.ml.Stack
  init_args: {inputs: [s2], output: optical, dtype: float32}
- class_path: geosave.ml.Stack
  init_args: {inputs: [s1], output: radar, dtype: float32}
```

### Custom steps

[Write a custom step](preprocessing.md#write-a-custom-step) using
`RasterStep.apply` to update each named raster independently, or
`Step.__call__` to read several rasters or add a key. Both share the same
ordered recipe during training and prediction.

A [custom product](../reference/products.md) implements
`load(region, *, geobox=None) -> xr.Dataset`. Pass it in `Ingestor.products`
to use the same ingestion and preprocessing as the built-in products. See the
[ML reference](../reference/ml.md) and the [training config](train.md#the-config).
