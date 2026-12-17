# Train

<ol class="gs-flow">
<li><strong>Configure</strong>Choose data and method</li>
<li><strong>Fit</strong>Learn weights</li>
<li><strong>Test</strong>Check held-out data</li>
<li><strong>Release</strong>Save a pipeline</li>
</ol>

```python title="With a Lightning Trainer, module and DataModule"
from geosave.ml import AutoPipeline

trainer.fit(module, datamodule=data)

pipeline = AutoPipeline.from_training(module, data)
```

Install the [ML extra](../get-started/install.md#extras). Start with the
[offline CPU check](#train-on-the-sample-pair), [train on your files](#create-a-workspace)
or [resume a checkpoint](#resume-training). See [notebook 05](../examples/05_training.md)
for a custom training method.

## Choose a task and method

| I have… | Method and target contract | Download |
| --- | --- | --- |
| Class IDs for each pixel | [Supervised segmentation](../reference/tasks.md#segmentationsupervised) | [supervised.yaml](../examples/supervised.yaml) |
| Additional unlabelled images | [FixMatch](../reference/tasks.md#segmentationfixmatch) | [fixmatch.yaml](../examples/fixmatch.yaml) |
| Measurements such as canopy height | [Regression](../reference/tasks.md#regressionsupervised) | [regression.yaml](../examples/regression.yaml) |
| The teaching dataset from [00](../examples/00_quickstart.md) | [Dynamic World quickstart](#quickstart-segmentation) | [quickstart.yaml](../examples/quickstart.yaml) |

## Create a workspace

```bash
geosave create landcover
cd landcover
```

Save your chosen YAML in `configs/`. Put the training table and rasters
in `data/`. Run the [generated launcher](../reference/cli.md) from this
directory. The examples below use `supervised.yaml` and its logger path.

## The table

```text title="data/table.csv"
image,target,split
train/scene_a.tif,train/scene_a_target.tif,train
train/scene_b.tif,train/scene_b_target.tif,train
val/scene_c.tif,val/scene_c_target.tif,val
test/scene_d.tif,test/scene_d_target.tif,test
```

Each row pairs an image or series with a target. File paths are relative
to the table. [Build your splits and check a pair](training-data.md)
before fitting. The YAML determines the table path and column names.

## The config

### LightningCLI configuration

Each `class_path` names a class or factory. Its `init_args` are the keyword
arguments you would pass in Python. Choose the training module and DataModule
from the same method package.

| YAML path | Python equivalent |
| --- | --- |
| `seed_everything` | The seed passed to `L.seed_everything()` |
| `trainer` | Arguments to `L.Trainer()` |
| `model` | The Lightning module passed to `trainer.fit()` |
| `model.init_args.model` | The network passed to that module, built by `gs.create_torch_model()` |
| `data` | The DataModule passed as `datamodule` to `trainer.fit()` |

### Match the config to your files

| Check | Match |
| --- | --- |
| Observations | `raster_columns` to table columns. The Dataset opens the files. |
| Model inputs | [Preprocessing outputs](preprocessing.md#select-or-rename-the-final-rasters) to model keys, bands, units and dtypes. |
| Targets | [Class IDs or measurement bands](../reference/tasks.md) to the network's output channels. |
| Regional prediction | Set `ingestor` for the products a release can fetch. Omit it for local inputs only. |

The supervised example uses four bands, two classes and nodata 255.
The first fit downloads pretrained DINOv3 weights unless cached. For RGB
channel order, set `SelectBands` to `[B04, B03, B02, B08]` before training
and keep that order at prediction time.

[Inspect one row](preprocessing.md#which-keys-change) before training.
Decode packed data before normalization. If needed, fill missing inputs
before stacking. A dtype conversion alone preserves raw digital numbers.

The optimizer and scheduler use `class_path` and `init_args` too. The
parser binds the options and leaves the first argument open. At training
time, `configure_optimizers` passes the parameter groups to the optimizer,
then passes that optimizer to the scheduler. The first matching group
sets the options for each parameter. Unmatched parameters use the
optimizer defaults. The scheduler steps once per epoch.

### Augment training chips

```yaml title="Under data.init_args"
augmentations:
  - class_path: kornia.augmentation.RandomHorizontalFlip
    init_args: {p: 0.5}
```

Keep spatial changes aligned across sensors, dates and targets.
Use [augmentation groups](../reference/ml-torch.md#geosave.ml.torch.create_augmentation_sequence)
to choose between transforms. Validation, testing and prediction keep the
original orientation.

## Fit and test

Run from the workspace root. The first command prints the parsed
configuration. It does not open your rasters. [Check a pair](training-data.md#check-a-pair)
before the second command trains for up to 16 steps. Increase `max_steps`
for a full run.

```bash
python main.py fit --config configs/supervised.yaml --print_config
python main.py fit --config configs/supervised.yaml
```

Use your run's checkpoint to test on the held-out split.

```bash
python main.py test --config configs/supervised.yaml \
    --ckpt_path artifacts/segmentation-supervised/version_0/checkpoints/last.ckpt
```

### Monitor training

Compare `train_loss_epoch` with `val_loss` at each epoch. `train_loss_step`
shows individual batches. The workspace's TensorBoard examples use versioned
directories under `artifacts/`. The regression recipe uses CSV logs.

[![Training loss by epoch and step alongside validation loss](../assets/examples/tensorboard.png)](../examples/00_quickstart.md#live-tensorboard-optional)

Run `tensorboard --logdir artifacts` from the workspace. Filter tags by
`loss` to compare step loss, epoch loss and validation loss.
[See the dashboard from notebook 00](../examples/00_quickstart.md#live-tensorboard-optional).

To log to MLflow, select `lightning.pytorch.loggers.MLFlowLogger` under
`trainer.logger` and install the `mlflow` extra. The logger reads
`MLFLOW_TRACKING_URI`.

### Resume training

For the supervised workspace recipe, pass the previous run's checkpoint
to **fit**. If the run already reached its limit, increase the total.
This example continues to 32 optimizer steps, including those already completed.

```bash
python main.py fit --config configs/supervised.yaml \
    --ckpt_path artifacts/segmentation-supervised/version_0/checkpoints/last.ckpt \
    --trainer.max_steps 32
```

If you also set `max_epochs`, make sure it allows further training. The
first limit reached ends the run. Check the logger version for the new run.

Keep the original model, data and optimizer configuration. A training
checkpoint restores training progress and optimizer state. A
[released pipeline](release.md) supplies inference weights and settings.

## Predict and release

[Restore a checkpoint or use a live training session](release.md#release-a-pipeline)
to save the trained model and its prediction settings. Then
[predict over a region or supply your own imagery](pipeline.md).

## Quickstart segmentation

[`examples/configs/quickstart.yaml`](../examples/quickstart.yaml)
shares the [quickstart notebook’s](../examples/00_quickstart.md)
model and data setup with SmallCNN, a U-Net decoder, four bands, nine classes and 256-pixel chips.
The file includes the class remapping and colours from the teaching dataset.
[Notebook 00](../examples/00_quickstart.md#create-the-pipeline) adds a
[cloud mask](../reference/ml.md#mask-predictions) after training. The CLI
recipe leaves prediction masking off.
The CLI recipe uses a versioned TensorBoard run and an epoch checkpoint.
Use that checkpoint for [release](#predict-and-release). The notebook sets a
fixed run name and resumes from `last.ckpt` until it reaches two total epochs.

Run from `examples/` after the notebook downloads the data. The table path
is relative to that directory.

```bash
geosave create landcover
python landcover/main.py fit --config configs/quickstart.yaml
```

## Train on the sample pair

Save the [image](../assets/training-image.tif) and
[labels](../assets/training-labels.tif) in a new folder. In a checkout,
copy both from `docs/assets/`. Run these blocks in order from that folder.
They use the CPU and need no further downloads.

The [sample pair](https://github.com/weedkat/geosave/blob/main/docs/assets/README.md#training-pair)
covers 256 × 256 pixels. The image holds four reflectance bands. The label
file supplies the class legend and uses 255 for unlabelled pixels. Create
a one-row table that pairs them for training.

```python
from pathlib import Path

import geosave as gs

image = gs.open_raster("training-image.tif")
labels = gs.open_raster("training-labels.tif")["label"]
assert image.gs.geobox == labels.gs.geobox

bands = ["red", "green", "blue", "nir"]
class_map = labels.gs.flags.class_map
print(class_map)

Path("pair.csv").write_text(
    "image,target,split\n"
    "training-image.tif,training-labels.tif,train\n"
)
```

The DataModule reads the `image` column, decodes the bands in the order
above and stacks them into a single model input named `image`. Training draws
one random 128 × 128 crop from the image and its matching labels.

```python
from geosave.ml import MaskAndScale, SelectBands, Stack
from geosave.ml.torch.tasks.segmentation.supervised import SemSegDataModule

data = SemSegDataModule(
    "pair.csv",
    raster_columns=["image"],
    class_map=class_map,
    nodata=255,
    preprocessing=[
        SelectBands(bands, targets=["image"]),
        MaskAndScale(targets=["image"]),
        Stack(inputs=["image"], output="image", dtype="float32"),
    ],
    chip_size=128,
    batch_size=1,
)
```

Fit a small network for one batch. This run checks that the data and model
work together. It has no validation split and cannot measure accuracy.

```python
import lightning as L

import geosave as gs
from geosave.ml.torch.tasks.segmentation.supervised import SemSegModule

L.seed_everything(0)

num_classes = len(class_map)
model = gs.create_torch_model(
    "segmentation", in_channels=4, input_size=128, num_classes=num_classes
)
module = SemSegModule(model, num_classes=num_classes, nodata=255)

trainer = L.Trainer(
    accelerator="cpu",
    max_epochs=1,
    limit_val_batches=0,
    logger=False,
    enable_checkpointing=False,
)
trainer.fit(module, datamodule=data)
```

Save and reload the pipeline. Give it just the image. It repeats the
preparation above and merges the four chip predictions on the original grid.

```python
from geosave.ml import AutoPipeline

pipeline = AutoPipeline.from_training(module, data)
pipeline.save_pretrained("sample-pipeline")

released = AutoPipeline.from_pretrained("sample-pipeline")
output = released(rasters={"image": image}, device="cpu")
class_ids = output.class_ids

assert class_ids.gs.geobox == image.gs.geobox
assert class_ids.gs.flags.class_map == class_map
print(class_ids.dims, class_ids.shape)
```

```text
('time', 'y', 'x') (1, 256, 256)
```

The single date comes from the image. Supply a Dataset with the same
band names. [Try it on the first map](pipeline.md#use-imagery-you-already-have)
or [inspect its inputs](pipeline.md#inspect-the-inputs-and-reuse-the-model).
