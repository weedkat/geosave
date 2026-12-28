# Extend GeoSave

Choose the part of the workflow you want to change. In a [workspace](train.md#create-a-workspace),
place importable packages beside `main.py`. Point the experiment's
`class_path` at the class you want to use.

| Change | Interface | Worked example |
| --- | --- | --- |
| Acquire a new source | Product with `load(region, *, geobox=None)` | [02 · Satellite imagery](../examples/02_sources.md#connect-your-own-data-source) |
| Transform rasters | `RasterStep` | [Custom preprocessing](preprocessing.md#write-a-custom-step) |
| Replace the encoder or decoder | `Module` and `ModelBuilder` | [03 · Model](../examples/03_model.md) |
| Add a prediction rule | `BasePipeline` | [04 · Forest pipeline](../examples/04_pipeline.md) |
| Customize batches, loss or optimizer | Dataset, DataModule and LightningModule | [05 · Training](../examples/05_training.md) |

## Develop a model

Declare input and output keys on each [module](models.md#design-your-own-model).
A compatible model can use the existing training method. Verify its tensor
shapes before connecting a Dataset. Preserve preprocessing, channel order
and the output legend when [sharing the pipeline](release.md).

## Supply application inputs

Declare the `PipelineInput` and `PipelineOutput` subclasses as `input_type`
and `output_type` on your `BasePipeline` subclass. List the input fields and
execution settings as keyword-only parameters of `__call__` so editors can
show their names, types and defaults.

Construct the Pydantic input from the fields before acquiring data. Pass
execution settings such as `device` directly to the stage that needs them.
When composing pipelines, you can forward the fields to a pipeline that
already validates them. [Notebook 04](../examples/04_pipeline.md#build-a-forest-pipeline)
does this before applying a threshold to the tree probability.

## Develop a training method

For a new method, define a Dataset that returns a sample, a DataModule
that builds loaders and a LightningModule that consumes their batches.
Use ordinary Lightning training. To release through GeoSave, expose the
trained network as `module.model` and implement `data.create_pipeline(model)`
with the inference preprocessing and prediction settings.

```python title="With the Trainer and custom classes from notebook 05"
from geosave.ml import AutoPipeline

trainer.fit(module, datamodule=data)

pipeline = AutoPipeline.from_training(module, data)
pipeline.save_pretrained("my-pipeline")
```

## Change how data reaches the model

Start with the [table columns](training-data.md) and [preprocessing recipe](preprocessing.md).
For a different file layout, override the Dataset's readers. For a different
batch format, adapt the module that consumes it. Check the
[batch and evaluation contracts](../reference/tasks.md#shared-raster-contract)
before replacing either side.

## Check the release

[Reload the saved pipeline](release.md#check-a-held-out-prediction) in a
fresh process with custom components installed. Compare the output type, coordinates and values on a held-out example. The recipient should be able
to predict without the training table or checkpoint.
