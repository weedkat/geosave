# GeoSave

GeoSave lets you train with a built-in method or develop your own method or
model. Release the trained model with its pipeline so others can predict over
a region or inspect the inputs and use the model independently. The same
geospatial tools also work on their own to prepare, publish and explore data.

## Language

### Data

**Raster**

Measurements or classifications on a grid. A CRS locates the grid on Earth.
GeoSave opens a raster as an xarray Dataset. It can also hold data about
the observations, such as a cloud percentage for each date.
_Avoid_: image (except as a model input), scene, layer

**Spatial variable**

A Dataset data variable with both spatial dimensions, in any order.
Examples include `red(time, y, x)`, `dem(y, x)` and `cloud_mask(time, y, x)`.

**Nonspatial variable**

A Dataset data variable missing one or both spatial dimensions, such as
`cloud_cover(time)` or `scan_angle(x)`. Coordinates belong to neither group.

**GeoTensor**:
Raster pixels as a tensor for a model. Each item keeps its own affine
transform, CRS and optional acquisition dates in Unix nanoseconds. Time comes
first, then band, then `y, x`. Band names and attributes stay in xarray.
Select an item to recover its GeoBox, then use `gs.wrap_raster` to put
values back on the grid.

**Band**

One measurement or classification in a raster. Selecting a spatial variable
such as `scene["red"]` gives its DataArray. In a multiband DataArray, the
labels along the `band` dimension identify the bands.
_Avoid_: layer

**Channel**

One position along a tensor's channel axis. Selecting `red` and `nir` in
that order for a model makes `red` the first input channel.

**Raster tree**:
A DataTree whose leaves are rasters, as in a grouped Zarr store.
_Avoid_: sources, inputs

**Named rasters**:
A flat mapping from source or model input names to native Datasets or
DataArrays. Training reads file paths from `raster_columns` in the table.
Each column name becomes a key in `NamedRasters`. A step selects
rasters by key and bands by their names within a raster.

**Leaf**:
A raster node of a raster tree, without children.
_Avoid_: group (a node in a file format)

**Vector**:
Geometries with attributes, one row per geometry: a GeoDataFrame.
_Avoid_: shapes, features

**Record**:
One row of a vector.
_Avoid_: feature

**Catalog**:
A GeoDataFrame with one STAC Item per row. Its `.stac` accessor opens the assets,
explores the Items and saves the table as STAC GeoParquet. The model reads
values and context from the selected rasters.
_Avoid_: inventory, index

**Item**:
A STAC record describing one observation or derived product by its footprint,
time, properties and assets. A native Item is a PySTAC object.
_Avoid_: observation row

**Asset**

A STAC Item's reference to a resource. The asset key, such as `"image"`,
identifies the entry in `item.assets`. Its `href` locates the file. One file
can hold several bands. Assets of the same Item can have different grids.
_Avoid_: layer

**Collection**:
The product family Items belong to, such as Sentinel-2 L2A.
_Avoid_: dataset, source

**Region**:
A geometry with an optional timespan, independent of any pixel grid.
A product uses the region to find observations. A STAC Item needs a dated region.
_Avoid_: AOI, extent

**Place**:
A named location on Earth as OpenStreetMap maps it: an outline polygon, or a point when mapped as a node. `gs.search_places` finds places by name; 
_Avoid_: geocode result

**Address**:
The names of the areas a location lies in, such as its city, state and country. `GeoRegion.reverse_geocode` looks it up. It has no outline.
_Avoid_: place

**Grid**:
The affine transform and shape that place a raster's pixels, and the CRS that places the grid on Earth; a picture without georeferencing has a grid in pixel units and no CRS. Resolution alone is not a grid.
_Avoid_: extent, resolution

**Timespan**:
The whole time a region, raster or table covers, as a `Timespan`. It includes
both its start and its end, in UTC. Equal ends describe an instant.
_Avoid_: coverage, period

**Observation**:
One label on a raster's time dimension.
_Avoid_: acquisition (unless one sensor pass), frame

**URL path**:
Any path or URL GeoSave reads or writes, local or remote; the `URLPath` type, after fsspec's `urlpath`.
_Avoid_: location, URI, store

### Metadata

**Metadata property**

A field read and assigned on `.gs`, such as `band.gs.units` or `scene.gs.title`.
The value lives in the raster's `attrs`, which an assignment changes in place.

**Nodata**:
The stored code for a missing pixel. A target uses it for pixels without a
class. The loss and metrics skip these pixels through PyTorch's `ignore_index`.
A decoded measurement uses NaN for a missing pixel.
_Avoid_: ignore index

**Packed data**:
Stored values with CF packing in `attrs`. Decoding masks nodata and applies
the scale factor and offset. The packing moves to `encoding` so a writer
can pack the measurements again. Declared validity limits remain metadata.
_Avoid_: DN outside Sentinel-2

**Raster encoding**

How a decoded band is stored: xarray's `band.encoding`, with the storage dtype,
scale factor, offset and fill code. Computing new values drops it.

**Flags**

CF attributes that describe the meaning of each stored class value or bit.
`band.gs.class_map` reads the classes. Quality bits have no class map.
A **legend** pairs class names with display colours. `band.gs.write_legend`
returns a copy with a new one.
_Avoid_: codes

**Class map**

A mapping from class IDs to names. GeoSave writes it to predictions as flags.
_Avoid_: labels, classes

**Color map**:
Class values mapped to display colours.
_Avoid_: palette (a colour sequence), colors

**STAC property**

An Item property requested through `with_properties` becomes a coordinate
along `time`. ODC combines values from Items in the same observation.

**Observation period**:
The start and end of the time a label stands for, held in the `start_datetime`
and `end_datetime` coordinates along `time`. NetCDF files store it as the CF
variable `time_bnds`.
_Avoid_: cells, time bounds (outside CF files)

### Temporal grouping and spatial chipping

**Bucket**:
One interval on a shared calendar, such as a day or a month.

**Temporal window**:
Consecutive buckets considered together. `size` counts buckets in a
window and `stride` counts buckets between successive starts.

**Temporal group**:
The observations selected for one complete temporal window.

**Random crop**:
A spatial window selected at random.

**Dataset sample**:
One item returned by a Dataset. In segmentation and regression, a training
sample is a random crop of a materialized row and its matching target.

**Composite**:
One observation reduced from several dates, such as the first complete
observation or the median of each band at each pixel in a month.
_Avoid_: mosaic, aggregate

**Mosaic**:
Tiles combined on one grid. For example, the Sentinel-2 product can use ODC
to fill gaps in each band from other tiles on the same solar day.

**Chip**:
A fixed-size square of pixels cut from a raster for a model.
_Avoid_: tile, patch

**Chip location**:
Where a chip sits: its source raster and pixel offset.

**Model context**:
Spatial and temporal features that a model uses alongside raster values, such as
the chip's centroid or each frame's day of year. GeoTensor exposes
`centroid`, `year`, `day_of_year`, `week` and `hour` on the pixel device.
Training and inference pass GeoTensors to the model. Each encoder reads
the grid and dates of its own input window.
_Avoid_: metadata, extras

**Merge window**:
The weights that blend overlapping chip values back onto the grid.
_Avoid_: window (alone)

### Publishing and sharing

**Publish data**:
Describe each observation in a STAC Item and save the Items together
in a catalog so someone else can find and open the data. For an existing
GeoTIFF, create the Item with `gs.stac.StacItem.from_region` and link the
file with `item.add_geotiff_asset`. For a dated raster, pass `save_to` to
`StacItem.from_da` to write one COG or `StacItem.from_ds` to write one
COG per spatial variable. Both methods link the new files to the Item.

**Publication version**:
One set of asset files written by one regression `output.to_stac_catalog(...)` call.
Publishing a replacement creates a new asset folder. The catalog path and
the Item IDs for the same observations can stay the same.

**Explorer**
An interactive map of rasters, vectors and catalogs. View Item footprints,
[open their assets](docs/guides/explore.md#browse-a-published-catalog)
or inspect the selected rasters on one timeline.

**Raster group**
A virtual datacube of compatible catalog tiles. Each observation is a
mosaic. The group shares a style and an optional polygon clip across dates.
Explorer can show each observation or composite them by day, week, month or year.

**Observed coverage**
The fraction of a polygon with valid measurements on a given observation.
The [biomass analysis](docs/guides/explore.md#biomass-over-time) reports
the mean density over that observed area.

**Serve a map**:
Run an Explorer as a web application with `.serve()`. People open the map
in a browser while the server reads the data.

### Pipeline

**Pipeline**:
A deployable workflow defined by a `BasePipeline` subclass. Its author
defines the components and execution order. `AutoPipeline` builds a workflow
from a training task (`from_training`), a recipe (`from_config`) or a
release with saved weights (`from_pretrained`). A `TorchPipeline` saves one
GeoSave model alongside the workflow recipe.

Use `pipeline(rasters=rasters)` for supplied observations or
[request regional acquisition](docs/guides/pipeline.md#predict-over-a-region)
with `region`, `bbox` or `place`. Each call returns the task output.
_Avoid_: processor, runner

**Stage**:
One responsibility in a pipeline, such as ingesting, preprocessing or predicting.
A stage can also run on its own.
_Avoid_: role, processor

**PipelineInput**:
The base class for a prediction request. Each workflow declares and validates
its own fields. Built-in raster inputs use `to_region()` to resolve an area
and dates. The pipeline binds supplied observations to their source names
before preprocessing.

**NamedRasters**:
A mapping of names to xarray Datasets or DataArrays. Each preprocessing
step reads the keys named in its settings and returns an updated mapping.

**PipelineOutput**:
A pipeline's task-specific result. For example, `SegmentationOutput`
holds merged logits and derives class IDs, confidence and probabilities on demand.
Save one class map with `output.class_ids.gs.to_cog(...)`. Regression
writes dated raster assets with `to_stac_catalog()`. Classification
writes footprints with `to_geoparquet()`.

**Raster product**:
An object whose `load(region)` returns a georeferenced Dataset of raw
observations. Each band retains its storage units, nodata and metadata.

**Mask**:
A boolean raster. A named invalidity mask flags pixels with True. A
composite can exclude flagged observations. Inspect masks with `pipeline.preprocess(rasters)`.

**Ingestion**:
A pipeline's `ingest(data=data)` returns named observations. It uses supplied
rasters directly or loads the configured products for the input region.

**Materialization**:
Evaluating deferred raster operations and retaining the values in memory
or storage. Regional ingestion loads the raw observations into memory or
stages them in Zarr for lazy reads.

**Preprocessing**:
The ordered raster steps shared by training and prediction. Each step
receives named rasters. A `Rename` step changes mapping keys while preserving
the raster objects. The model's input names determine which rasters it receives.

**RasterStep**:
One operation on the mapping of named rasters. Each step implements
`__call__` and returns the updated mapping. For example, `SelectBands`
updates the selected entries or keeps the original under its existing key
when a separate `output` is requested.
Model inputs stay Datasets through every step. Their bands are stacked into
a GeoTensor just before the model.
_Avoid_: transform

**Raw outputs**:
Values a model produces before task-specific postprocessing. The dense
pipeline merges chip outputs on each temporal group's grid.

**Logits**:
The output name `logits` on dense and classification models. For
regression the values are continuous estimates. For classification and
segmentation they are raw class scores. Segmentation produces one score per class and pixel.
Image classification produces one score per class and temporal group.

**Confidence threshold**:
The minimum winning probability for a segmentation class. A pixel below
its winning class's threshold receives nodata. `ThresholdCalibrator` selects
per-class thresholds by maximizing a chosen score (IoU by default) across
labelled pixels.

**Estimates**:
Regression outputs, one channel per predicted quantity, such as biomass.
The regression pipeline gives each channel a variable name and optional unit.

**Prediction**:
The task output. Segmentation returns merged logits and regression returns
named estimates, with a time axis for dated groups.
Classification returns a GeoDataFrame with a class and confidence for each
temporal group's footprint.
_Avoid_: product, result

**Staging**:
Writing the ingested rasters to grouped storage once, so later stages read it lazily.
_Avoid_: cache

### Model

**Module**:
A PyTorch network with named inputs and outputs. Subclasses implement
`forward`. A `Module` can also connect a third-party network or compose
named children through TensorDict.

**Model**:
The module used for an end-to-end prediction. `ModelBuilder.add()` resolves
published constructor arguments in order and `build()` returns a `Module`.

**Named value**:
An entry in the TensorDict. A module reads `in_keys` and writes `out_keys`.
_Avoid_: port, tensor spec

**Published value**:
An attribute such as a channel count that a module offers to later
constructors. `ModelBuilder` fills omitted arguments with the most recent
published value of the same name, including arguments without defaults.

**Component**:
A torch building block shared across tasks: a metric, transform or criterion.
_Avoid_: module

**Target**:
What a model learns to predict. Segmentation targets contain a class ID per
pixel, with nodata for unknown classes. Regression targets contain a measured
value per variable and pixel, with NaN for missing measurements.
Classification targets are integer class IDs in the training table.
Masked image modelling uses the prepared pixel values before masking.
_Avoid_: label, ground truth, mask (except as Kornia's data key)

**Task**:
What a model predicts, such as segmentation, regression, classification or object detection.

**Method**:
How a task is trained, such as supervised, FixMatch, mean teacher or masked image modelling.
_Avoid_: recipe, strategy

**Masked image modelling (MIM)**:
Pretraining that hides spatial patches of one input and learns to reconstruct
their values. A patch covers the same location across bands and dates.

**Pseudo-label**

In FixMatch, the class predicted with sufficient confidence for a pixel in
an unlabelled chip. It supervises the same pixel in a more strongly
augmented view.

**DataModule**:
The Lightning class that defines how a method reads training data, splits it
and serves batches. Supervised and FixMatch DataModules expose the stages
used by `AutoPipeline.from_training(module, data)`.

**Checkpoint**:
A saved training state. Restore a checkpoint to resume training, transfer
a pretrained encoder or release a fine-tuned model.

**Release**:
A model and its inference stages saved together locally or on the Hugging
Face Hub. A pipeline release stores the model and stage settings together
in `config.json` alongside the trained weights. Access the network through
`pipeline.model` or save a Torch model on its own.
_Avoid_: export, artifact

### Workspace

**Workspace**:
A user-owned project created by `geosave create`. The launcher runs an
experiment config that selects the task and method. The user supplies the
data and may add custom model modules and training code.
_Avoid_: project, template, starter
