# Train

Create a workspace for one task and training method, point its config at your
data, and train with Lightning. Needs the `ml` extra.

## Create a workspace

```bash
geosave create landcover --task segmentation --method supervised
cd landcover
python main.py fit --config configs/supervised.yaml
```

The workspace is yours: the training config, `configs/pipeline.yaml` for
prediction, and the preprocessing both share. The training code comes from the
library, selected by `class_path`, so it updates with geosave. To edit it
instead, copy it into the workspace:

```bash
geosave create landcover --task segmentation --method supervised --copy-training
```

This puts the method's module, datamodule and dataset in `training/` and points
the config at them.

| Task | Methods |
| --- | --- |
| segmentation | `supervised`, `fixmatch` (semi-supervised with unlabelled imagery) |
| regression | `supervised`, `mean-teacher` (semi-supervised) |
| classification | `supervised` |
| pretraining | `mim` (masked image modelling) |

Run `geosave create` without options to choose interactively. `--task blank`
creates the skeleton instead: `configs/train.yaml` and your own `training/`
module, datamodule and dataset, which train on synthetic data until you replace
them. Notebooks go in the workspace root, where they import the workspace's
modules directly.

## The config

```yaml title="configs/supervised.yaml (excerpt)"
model:
  class_path: geosave.ml.torch.tasks.segmentation.supervised.Module
  init_args:
    model_chain:
      encoder: {name: dinov3, init_args: {in_channels: 4, input_size: 224}}
      decoder: {name: dpt}
      head: {name: segmentation, init_args: {num_classes: 2}}
    optimizer: {class_path: torch.optim.AdamW, init_args: {lr: 0.001}}
    param_groups: {encoder: {lr: 0.0001}}
data:
  class_path: geosave.ml.torch.tasks.segmentation.supervised.DataModule
  init_args:
    train:
      class_path: geosave.ml.torch.tasks.segmentation.supervised.RasterDataset
      init_args:
        images: [data/train/image.tif]
        targets: [data/train/label.tif]
        remap: {0: 0, 1: 1, 255: 255}
```

`model_chain` is a [model chain](models.md) config. `remap` maps every label
code to a class ID, so classes can be merged; the label raster's own nodata is
always ignored. Override any value on the command line, such as
`--trainer.max_epochs 5`.

Runs write checkpoints and TensorBoard logs under `artifacts/<model_name>/`.
Set `MLFLOW_TRACKING_URI` to also log to MLflow.

## Change the training

Subclass the library's `Module` or `DataModule` in the workspace and point the
config's `class_path` at your class. Every method's classes are listed in the
[task reference](../reference/tasks.md).

## Predict and release

```python title="In the workspace, after training"
from geosave.ml import Pipeline
from geosave.ml.torch.tasks.segmentation.supervised import Module

module = Module.load_from_checkpoint("artifacts/<model_name>/version_0/checkpoints/last.ckpt", weights_only=False)
pipeline = Pipeline.from_config("configs/pipeline.yaml", module.model)
pipeline.push_to_hub("your-account/landcover")
```

`weights_only=False` loads the training state your own run saved. See
[Pipeline](pipeline.md) to run it over a region and [Release](release.md) to
load it back.
