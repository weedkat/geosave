# GeoSave

GeoSave lets you train with a built-in method or develop your own method or
model. Release the trained model with its pipeline so others can predict over
a region or inspect the inputs and use the model independently. The same
geospatial tools also work on their own to prepare, publish and explore data.

## Language

### Data

**Raster**:
Pixels on a grid: a Dataset with one variable per band, or a DataArray. A grid with a CRS places them on Earth; a picture's grid has none.
_Avoid_: image (except as a model input), scene, layer

**Band**:
One channel of a raster: a variable of a Dataset, or a position on a DataArray's `band` dimension.
_Avoid_: layer, channel (except in a tensor)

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
pixels and context from the selected rasters.
_Avoid_: inventory, index

**Item**:
A STAC record describing one observation or derived product by its footprint,
time, properties and assets. A native Item is a PySTAC object.
_Avoid_: observation row

**Asset**:
A file an Item references by key and location (`href`). One raster asset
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
A named location on Earth as OpenStreetMap maps it: an outline polygon, or a point when mapped as a node. `gs.search_places` finds places by name; `GeoRegion.locate` names the place at a region.
_Avoid_: address, geocode result

**Grid**:
The affine transform and shape that place a raster's pixels, and the CRS that places the grid on Earth; a picture without georeferencing has a grid in pixel units and no CRS. Resolution alone is not a grid.
_Avoid_: extent, resolution

**Timespan**:
One start and one end covering a region or raster. A region includes both
endpoints. Equal endpoints describe an instant.
_Avoid_: coverage, period

**Observation**:
One label on a raster's time dimension.
_Avoid_: acquisition (unless one sensor pass), frame

**Cell**:
The period one time label stands for, from its start to its end.
_Avoid_: bounds, interval

**URL path**:
Any path or URL GeoSave reads or writes, local or remote; the `URLPath` type, after fsspec's `urlpath`.
_Avoid_: location, URI, store

### Metadata

**Attr group**:
Attrs that mean one value together, such as a scale factor with its offset.
_Avoid_: metadata block

**Stamp**:
Metadata a STAC load writes from the Items onto the loaded raster.
_Avoid_: enrichment, decoration

**Nodata**:
The stored code for a missing pixel. A target uses it for pixels without a
class. The loss and metrics skip these pixels through PyTorch's `ignore_index`.
A decoded measurement uses NaN for a missing pixel.
_Avoid_: ignore index

**Packed data**:
Stored values with CF declarations in `attrs`. Decoding excludes missing
codes and values outside the declared limits before applying scale and
offset. The declarations move to `encoding` so a writer can pack the
measurements again.
_Avoid_: DN outside Sentinel-2

**Flags**:
What each stored class value or bit means, as CF stores it. A **legend** is flags with display colors.
_Avoid_: codes

**Class map**:
A model's class values mapped to class names; it is written onto predictions as flags.
_Avoid_: labels, classes

**Color map**:
Class values mapped to display colours.
_Avoid_: palette (a colour sequence), colors

**STAC property**:
An Item property carried as a shared scalar coordinate or one value per
observation along a dimension such as `time`. When several Items form one
observation, ODC combines their values. The coordinate's `stac_property`
attribute records the original key even when the local name changes.

### Temporal grouping and spatial chipping

**Bucket**:
One interval on a shared calendar, such as a day or a month.

**Temporal window**:
Consecutive buckets considered together. `size` counts buckets in a
window and `stride` counts buckets between successive starts.

**Temporal group**:
The rasters `gs.iter_temporal` selects for one complete window. Each dated
input contributes one observation per bucket and keeps its actual dates.
Static inputs pass through unchanged. Entirely static inputs yield one group.
Grouping preserves the input container, spatial extent and lazy pixel data.

**Dataset sample**:
One item returned by a Dataset. In segmentation and regression, a training
sample is a random crop of one row with its matching target pixels.
An evaluation sample is an input chip with its index for spatial merging.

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
Spatial and temporal features that a model uses alongside pixels, such as
the chip's centroid or each frame's day of year. A module declares its readers in
`context`. The model exposes external tensor names in `model.in_keys`
and readers for derived inputs in `model.context`.
Training and prediction derive model context from the input rasters.
_Avoid_: metadata, extras

**Merge window**:
The weights that blend overlapping chip values back onto the grid.
_Avoid_: window (alone)

### Publishing and sharing

**Publish data**:
Write rasters as assets and describe them in STAC Items. Save the Items
together in a catalog so someone else can find and open the data.
`.gs.publish_items()` returns one Item per observation. Each DataArray,
Dataset variable or named DataTree leaf supplies one asset per Item.

**Publication version**:
One set of asset files written by one raster `output.publish(...)` call.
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
release with saved weights (`from_pretrained`).

Use `pipeline(rasters=rasters)` for loaded inputs or
[`pipeline(region=region)`](docs/guides/pipeline.md#predict-over-a-region)
to acquire missing inputs. Both forms return the task output.
_Avoid_: processor, runner

**Stage**:
One responsibility in a pipeline, such as ingesting, preprocessing or predicting.
A stage can also run on its own.
_Avoid_: role, processor

**PipelineInput**:
The base class for a pipeline's application input. Concrete classes declare
the fields accepted by each workflow.

**NamedRasters**:
A mapping of names to xarray Datasets or DataArrays. Raster steps declare
`in_keys` and `out_keys`. Inspect `pipeline.raster_sources` for source keys,
bands and fallback sources.

**PipelineOutput**:
A pipeline's task-specific result. For example, `SegmentationOutput`
holds merged logits and derives class IDs, confidence and probabilities on demand. Each
built-in output implements `publish` for its data.

**Raster product**:
A collection of named measurements that can supply raw observations for
a region. Each band retains its storage units, nodata and metadata.

**Mask**:
A boolean raster. A named invalidity mask flags pixels with True. A
composite can exclude flagged observations. Inspect masks with `preprocessor(rasters, return_all=True)`.

**RasterIngestor**:
The stage that supplies missing rasters by name from configured products.
Existing inputs pass through unchanged.
_Avoid_: loader, source

**Materialization**:
Evaluating deferred raster operations and retaining the values in memory
or storage. `RasterIngestorOutput.materialize()` loads only pending acquisitions.
Staged rasters can still be read lazily from Zarr.

**RasterPreprocessor**:
The pipeline stage that prepares named raster inputs for the model. The
DataModule builds one `RasterPreprocessor` from its ordered `preprocessing` steps.
Its `preprocessing_outputs` select and optionally rename the final raster keys.
Training and prediction share it so band order and pixel values agree.

**RasterStep**:
One operation on the mapping of named rasters. A `SingleRasterStep` processes
each entry in `targets` independently. By default its result replaces the
selected entry. With one target, `output` adds a new key and keeps the original.
`Stack` combines its ordered `inputs` into one DataArray. It writes only
the required `output` key, which may name one of those inputs.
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
per-class thresholds by maximizing IoU across labelled validation pixels.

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
An encoder, decoder, head or complete architecture. Built-in modules
inherit `Module` and read and write keys in a shared TensorDict.
_Avoid_: component, block, stage

**Model**:
A `Model` is a named `TensorDictSequential` with release support.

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
