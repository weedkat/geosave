# geosave.ml

Import pipeline components from `geosave.ml` with the
[`ml` extra](../get-started/install.md#extras). A [release](../guides/release.md)
bundles a model and its processing stages. Load it with
`Pipeline.from_pretrained("sample-pipeline")` after
[training on the sample pair](../guides/train.md#train-on-the-sample-pair).

## Run a pipeline

Create [`PipelineData`](#geosave.ml.PipelineData) with the
[input names and bands](../guides/pipeline.md#use-imagery-you-already-have)
expected by the release. Use the original four-band sample image here.

```python title="With sample-pipeline/ and sample-scene.tif in the current folder"
import geosave as gs
from geosave.ml import Pipeline, PipelineData

pipeline = Pipeline.from_pretrained("sample-pipeline")
scene = gs.open_raster("sample-scene.tif")

data = PipelineData(rasters={"image": scene})
result = pipeline(data, device="cpu")
class_ids = result.prediction["class_id"]
```

- For [region prediction](../guides/pipeline.md#predict-over-a-region), use
  `PipelineData(metadata={"region": region})` with a release that can fetch imagery.
- [`pipeline(data)`](#geosave.ml.Pipeline.__call__) returns `PipelineData`
  with an xarray Dataset in [`result.prediction`](#geosave.ml.PipelineData.prediction).
- If the release includes a [COG publisher](#geosave.ml.CogPublisher.__call__),
  call `published = pipeline.publisher(result, destination="maps")` on a dated
  result. Read the catalog from `published.metadata["catalog"]`.

## Configure stages

- [`Ingestor`](#geosave.ml.Ingestor) resolves [missing raw observations](../guides/pipeline.md#ingestion-options) by product name.
- [`Preprocessor`](#geosave.ml.Preprocessor) applies [ordered steps](../guides/preprocessing.md)
  such as [`Normalize`](#geosave.ml.Normalize) and [`Stack`](#geosave.ml.Stack) to named rasters.
  See [mixed dtypes and resampling](../guides/preprocessing.md#mixed-dtypes-and-resampling)
  and [choose between Step and RasterStep](../guides/preprocessing.md#write-a-custom-step).
- [PyTorch predictors](ml-torch.md#geosave.ml.torch.DensePredictor) sample,
  chip and merge before producing a [prediction](../guides/pipeline.md#data-shapes-and-ownership).
- [`CogPublisher`](#geosave.ml.CogPublisher) runs separately when you
  [publish a prediction](../guides/catalogs.md#publish-a-pipeline-prediction).

## Classes and calls

::: geosave.ml
    options:
      show_root_heading: false
      show_submodules: false
      filters: ["!^_", "!^model_config$", "^__call__$"]
