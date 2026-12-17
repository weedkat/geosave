# Models and training

<ol class="gs-flow">
<li><strong>Dataset</strong>Read a sample</li>
<li><strong>DataModule</strong>Load batches</li>
<li><strong>LightningModule</strong>Compute loss</li>
<li><strong>Trainer</strong>Update weights</li>
</ol>

```python title="With a Trainer, LightningModule and DataModule"
from geosave.ml import AutoPipeline

trainer.fit(module, datamodule=data)

pipeline = AutoPipeline.from_training(module, data)
```

The Trainer runs the learning loop. Each training step calls the model
on a batch and computes a loss. The optimizer uses that loss to update
the model's parameters.

## What changes between tasks?

| To change… | Start with |
| --- | --- |
| Which samples enter a batch | [Dataset and DataModule](../guides/training-data.md) |
| How tensors become predictions | [Model and its modules](../guides/models.md) |
| How to measure error and update weights | [Training method](../reference/tasks.md) |
| How to run the trained model on new observations | [Pipeline](prediction.md) |

A compatible network can be reused across tasks. For example, two output
channels can represent two class scores or two physical measurements.
The training method defines the objective. The pipeline interprets the outputs.

## What to keep

| Next operation | Keep |
| --- | --- |
| [Resume training](../guides/train.md#resume-training) | Lightning checkpoint, data and training configuration |
| [Reuse learned weights](../guides/release.md#save-and-load-a-model) | Model architecture and weights |
| [Predict on new data](../guides/release.md#release-a-pipeline) | Pipeline with the model and inference settings |

`from_training` calls `data.create_pipeline(module.model)`. A custom
DataModule defines which preparation and output settings travel with
the trained network. [Notebook 05](../examples/05_training.md) shows the
handoff with synthetic images.
