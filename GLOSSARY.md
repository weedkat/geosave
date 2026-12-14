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
Each column name becomes a key in `PipelineData.rasters`. A step selects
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

### Sampling

**Bucket**:
One calendar interval of temporal sampling, keeping at most one observation.
_Avoid_: slot, bin

**Temporal sample**:
The named rasters over consecutive buckets that every dated raster shares.
Timeless rasters alone form one sample. In supervised training, each
table row pairs one temporal sample with one target. The predictor can
process several samples per run.
_Avoid_: window, slice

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

**Context inputs**:
Spatial and temporal features that a model uses alongside pixels, such as
the chip's centroid or each frame's day of year. A type annotation such as
`Centroid[torch.Tensor]` selects the reader. `model.context_inputs` maps input
names to these readers. The batch holds the resulting tensors as `context`.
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
One set of asset files written by a run of `CogPublisher`.
Publishing a replacement creates a new asset folder. The catalog path and
the Item IDs for the same observations can stay the same.

**Explorer**:
An interactive map of rasters, vectors and catalogs. View Item footprints
from the catalog. To display their raster assets, [load the selected bands
and explore the Dataset](docs/guides/explore.md#browse-a-published-catalog).

**Serve a map**:
Run an Explorer as a web application with `.serve()`. People open the map
in a browser while the server reads the data.

### Pipeline

**Pipeline**:
The interface for using a trained model. It can obtain the imagery for a
region using its ingestor or work with supplied rasters. It prepares the
inputs, predicts and offers a publisher when configured.

To [predict over a region](docs/guides/pipeline.md#predict-over-a-region),
call `pipeline(PipelineData(metadata={"region": region}))`.
_Avoid_: processor, runner

**Stage**:
One responsibility in a pipeline, such as ingesting, preprocessing, predicting
or publishing. A stage can also run on its own.
_Avoid_: role, processor

**PipelineData**:
The value stages exchange. It carries named rasters, a prediction Dataset
or GeoDataFrame when available, and run metadata such as a region or a
published catalog.

**Raster product**:
A collection of named measurements that can supply raw observations for
a region. Each band retains its storage units, nodata and metadata.

**Mask**:
A boolean raster. A named invalidity mask flags pixels with True. A
composite can exclude flagged observations and a predictor can withhold
outputs where all sampled observations are invalid.

**Ingestor**:
The stage that supplies missing rasters by name from configured products.
Existing inputs pass through unchanged.
_Avoid_: loader, source

**Preprocessor**:
The pipeline stage that prepares named raster inputs for the model. The
DataModule builds one `Preprocessor` from its ordered `preprocessing_steps`.
Training and prediction share it so band order and pixel values agree.

**Step**:
One operation on the mapping of named rasters. A `RasterStep` processes
each entry in `targets` independently. By default its result replaces the
selected entry. With one target, `output` adds a new key and keeps the original.
`Stack` combines its ordered `inputs` into one DataArray. It writes only
the required `output` key, which may name one of those inputs.
_Avoid_: transform

**Predictor**:
The stage that selects temporal samples, runs the model and turns its
outputs into predictions. Dense predictors cut chips and merge their
outputs on the sample grid. Classification uses the complete sample.
Object detection locates chip boxes on that grid and removes duplicates
within each class and temporal sample.
_Avoid_: runner, postprocessor

**Raw outputs**:
Values a model produces before task-specific postprocessing. The dense
predictor merges chip outputs on each temporal sample's grid.

**Logits**:
Raw class scores. Segmentation produces one score per class and pixel.
Image classification produces one score per class and sample.

**Estimates**:
Regression outputs, one channel per predicted quantity, such as biomass.
The regression predictor gives each channel a variable name and optional unit.

**Prediction**:
The postprocessed model output. For the dense predictors this is an xarray
Dataset on the output grid, with a time axis for dated samples.
Image classification and object detection return GeoDataFrames.
Classification assigns a class and confidence to a sample's footprint.
Detection assigns a class and score to each retained box polygon.
_Avoid_: product, result

**Publisher**:
The optional stage that writes a prediction to a destination. `CogPublisher`
writes the COGs and STAC GeoParquet file and puts the catalog in the
returned stage metadata.
_Avoid_: persistor, exporter

**Staging**:
Writing the ingested rasters to grouped storage once, so later stages read it lazily.
_Avoid_: cache

### Model

**Module**:
An `nn.Module` a model chain composes: an encoder, decoder, head or monolith.
_Avoid_: component, block, stage

**Model chain**:
Modules run in written order, connected by named values.
_Avoid_: model graph, network

**Named value**:
A value inside a model chain, read and written by name. A module's class declares
the names it reads, `inputs`, and writes, `outputs`.
_Avoid_: port, tensor spec

**Published value**:
A constructor value a module offers the modules built after it, such as its channel counts.

**Component**:
A torch building block shared across tasks: a metric, transform or criterion.
_Avoid_: module

**Target**:
What a model learns to predict. Segmentation targets contain a class ID per
pixel, with nodata for unknown classes. Regression targets contain a measured
value per variable and pixel, with NaN for missing measurements.
Classification targets are integer class IDs in the sample table.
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
and serves batches. For supervised tasks, FixMatch and MIM it also builds the pipeline
around the trained model with `create_pipeline(model)`.

**Checkpoint**:
A saved training state. Supervised, FixMatch and MIM checkpoints can restore
the LightningModule and DataModule to resume work or build a release.

**Release**:
A model and its inference stages saved together locally or on the Hugging
Face Hub. A pipeline release holds the stage configuration in `config.json`
and the independently loadable model under `model/`. A model chain can
also be saved on its own.
_Avoid_: export, artifact

### Workspace

**Workspace**:
A user-owned project created by `geosave create`. The launcher runs an
experiment config that selects the task and method. The user supplies the
data and may add custom model modules and training code.
_Avoid_: project, template, starter
