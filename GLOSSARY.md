# GeoSave

GeoSave turns geospatial data into model inputs and model outputs back into
geospatial data, keeping each value's place, time and meaning throughout.

## Language

### Data

**Raster**:
Pixels on a georeferenced grid: a Dataset with one variable per band, or a DataArray.
_Avoid_: image (except as a model input), scene, layer

**Band**:
One channel of a raster: a variable of a Dataset, or a position on a DataArray's `band` dimension.
_Avoid_: layer, channel (except in a tensor)

**Raster tree**:
A DataTree whose leaves are rasters. In a pipeline it has one leaf per collection.
_Avoid_: sources, inputs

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
A vector whose rows are STAC Items, used to discover and select data. It is never a model input.
_Avoid_: inventory, index

**Item**:
One STAC Item: an observation's footprint, time, properties and assets.
_Avoid_: observation row

**Asset**:
One file of an Item.
_Avoid_: layer

**Collection**:
The product family Items belong to, such as Sentinel-2 L2A.
_Avoid_: dataset, source

**Region**:
A geometry with an optional timespan, independent of any pixel grid.
_Avoid_: AOI, extent

**Grid**:
The CRS, affine transform and shape that place a raster's pixels. Resolution alone is not a grid.
_Avoid_: extent, resolution

**Timespan**:
One start and one end covering a region or raster.
_Avoid_: coverage, period

**Observation**:
One label on a raster's time dimension.
_Avoid_: acquisition (unless one sensor pass), frame

**Cell**:
The period one time label stands for, from its start to its end.
_Avoid_: bounds, interval

**Location**:
Any path or URL GeoSave reads or writes, local or remote.
_Avoid_: URI, store

### Metadata

**Attr group**:
Attrs that mean one value together, such as a scale factor with its offset.
_Avoid_: metadata block

**Stamp**:
Metadata a STAC load writes from the Items onto the loaded raster.
_Avoid_: enrichment, decoration

**Nodata**:
The stored value that marks a missing pixel. It is never a class.
_Avoid_: ignore index (the value a loss skips)

**Packed data**:
Stored values that decode to physical values through a scale factor and offset.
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
An Item property carried as a coordinate along the raster's time dimension.

### Sampling

**Bucket**:
One calendar interval of temporal sampling, keeping at most one observation.
_Avoid_: slot, bin

**Temporal sample**:
One model input in time: consecutive buckets of a prepared raster tree.
_Avoid_: window, slice

**Composite**:
One observation reduced from several, such as a monthly median.
_Avoid_: mosaic, aggregate

**Chip**:
A fixed-size square of pixels cut from a raster for a model.
_Avoid_: tile, patch

**Chip location**:
Where a chip sits: its source raster and pixel offset.

**Context**:
Non-pixel model inputs read from a raster beside its pixels, such as its centroid or day of year.
_Avoid_: metadata, extras

**Merge window**:
The weights that merge overlapping chip logits back onto the grid.
_Avoid_: window (alone)

### Pipeline

**Pipeline**:
The interface for using a model: a region in, a published prediction out.
_Avoid_: processor, runner

**Stage**:
One step of a pipeline: ingest, preprocess, predict or publish.
_Avoid_: role, processor

**Ingestor**:
The stage that builds one collection's raster over a region.
_Avoid_: loader, source

**Step**:
One preprocessing operation from a raster tree to a raster tree.
_Avoid_: transform

**Predictor**:
The stage that runs a model over chips of each temporal sample, merges its logits and postprocesses them into the task's prediction.
_Avoid_: runner, postprocessor

**Logits**:
A model's raw output, merged from chips before any postprocessing.
_Avoid_: scores, outputs

**Prediction**:
The postprocessed model output over a region: a predicted raster for dense tasks, predicted geometries for detections.
_Avoid_: product, result

**Publisher**:
The stage that writes a prediction in one product format.
_Avoid_: persistor, exporter

**Staging**:
Writing an ingested raster tree to storage once, so later stages read it lazily.
_Avoid_: cache

### Model

**Module**:
An `nn.Module` a model chain composes: an encoder, decoder, head or monolith.
_Avoid_: component, block, stage

**Model chain**:
Modules run in written order, connected by named values.
_Avoid_: model graph, network

**Named value**:
A value inside a model chain, read and written by name.
_Avoid_: port, tensor spec

**Published value**:
A constructor value a module offers the modules built after it, such as its channel counts.

**Component**:
A torch building block shared across tasks: a metric, optimizer setup, transform or criterion.
_Avoid_: module

**Task**:
What a model predicts: segmentation, regression, classification or pretraining.

**Method**:
How a task is trained, such as supervised, FixMatch, mean teacher or masked image modelling.
_Avoid_: recipe, strategy

**Release**:
A model chain or pipeline saved to the Hugging Face Hub with its configuration and weights.
_Avoid_: export, artifact

### Workspace

**Workspace**:
A user-owned project created from a starter, holding configs and processing code.
_Avoid_: project, template

**Starter**:
The bundled files a workspace is created from: one task with one method.
_Avoid_: template, scaffold
