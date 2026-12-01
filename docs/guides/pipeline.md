# Pipeline

A pipeline is how a trained model is used: give it a region, get a published
map. Like a Hugging Face pipeline it wraps the model with everything around
it, here one stage per geospatial concern. Needs the `ml` extra.

```text
GeoRegion ─▶ ingestors ─▶ preprocessor ─▶ predictor (model) ─▶ publisher ─▶ files
```

| Stage | Does | Library stages |
| --- | --- | --- |
| ingestor | builds one collection's raster over the region | `Sentinel2L2AIngestor`, `Sentinel1RTCIngestor` |
| preprocessor | prepares the model inputs and splits them into temporal samples | steps `MaskAndScale`, `Composite`, `Stack` |
| predictor | runs the model over chips of each sample, merges the logits and postprocesses them for the task | PyTorch: `geosave.ml.torch.SegmentationPredictor`, `RegressionPredictor` |
| publisher | writes the prediction | `CogPublisher` |

## Use a released pipeline

```python title="Needs a released pipeline"
import geosave as gs
from geosave.ml import Pipeline

pipeline = Pipeline.from_pretrained("org/landcover-s2")
region = gs.GeoRegion.from_bbox((-121.82, 38.52, -121.79, 38.55), timespan="2025-06")

classes = pipeline(pipeline.ingest(region))
files = pipeline.publisher(classes, "s3://bucket/landcover/2025-06")
```

`ingest` reads every collection once into a raster tree, one leaf per
ingestor; pass `staging_folder=` to stage a large region as Zarr instead of
memory. The prediction is a Dataset on the region's grid, such as `class_id`
per `(time, y, x)`.

## The predictor

A predictor stands on its own: prepared raster trees in, a Dataset out. It
belongs to its task and to its model's framework, so it is exported by that
framework's namespace: `geosave.ml.torch` for a PyTorch `ModelChain`.

```text
temporal samples   leaf <name>: (band, y, x) or (time, band, y, x)
  chips            per leaf: (batch, band, size, size), passed to the model by leaf name
  logits           (batch, class, size, size)
  merged           per sample: (class, y, x) on its grid, overlaps weighted by `window`
  postprocessed    segmentation: softmax, argmax, per-class thresholds -> uint8 class_id
                   regression: one variable per band
prediction         Dataset ((time,) y, x)
```

`context` maps the model's non-pixel inputs to their readers, such as
`{centroid: centroid, day_of_year: day_of_year}`, read from each chip. Change detection trained as
segmentation of change classes uses `SegmentationPredictor`; the
preprocessor decides whether each sample holds two dates in one leaf or in
two.

## Build one

A pipeline is configured like a Lightning run, by `class_path` and
`init_args`; the model is passed separately and given to the predictor:

```yaml title="pipeline.yaml"
ingestors:
  - class_path: geosave.ml.Sentinel2L2AIngestor
    init_args: {name: s2, bands: [B02, B03, B04, B08, SCL]}
preprocessor:
  class_path: geosave.ml.Preprocessor
  init_args:
    steps:
      - class_path: geosave.ml.MaskAndScale
      - class_path: geosave.ml.Composite
        init_args: {freq: MS, method: median}
    time_freq: MS
predictor:
  class_path: geosave.ml.torch.SegmentationPredictor
  init_args:
    size: 224
    overlap: 0.25
    window: hann
    class_map: {0: water, 1: trees, 2: crops}
    thresholds: {1: 0.6}
publisher:
  class_path: geosave.ml.CogPublisher
```

```python title="With your trained model"
pipeline = Pipeline.from_config("pipeline.yaml", model)
```

A custom stage subclasses the stage's base class (`RasterIngestor`, `Step`,
`Predictor`, `Publisher`) and keeps its `__call__` signature; the values
stages pass are typed in [`geosave.ml.pipeline.typing`](../reference/ml.md#values-stages-pass).

**Next:** [release the pipeline](release.md).
