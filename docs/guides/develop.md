# Develop a model or training method

Start in the [segmentation workspace](train.md#create-a-workspace). The
examples below are independent. The [model example](#develop-a-model)
runs in Python and the [training step example](#develop-a-training-method)
uses the YAML launcher. Put your Python packages beside `main.py` so
both the launcher and notebooks at the workspace root can import them.

| What you want to change | Where to work | What you can keep |
| --- | --- | --- |
| Architecture or model inputs | `modules/` and a `ModelChain` | Training method and compatible DataModule |
| Learning objective or training step | `training/module.py` | Model, data loading and evaluation |
| File layout or batch contents | `training/dataset.py` and `training/datamodule.py` | Model and any training steps that accept the batch |
| How a released model obtains imagery or interprets outputs | [Pipeline stages](pipeline.md#custom-steps) | The trained weights when the model inputs still match |

## Develop a model

For the four-band, two-class [training example](train.md#the-config), a
small baseline can classify each pixel from its four band values. Create
`modules/__init__.py` and put this class in `modules/pixel.py`.

```python title="modules/pixel.py"
import torch
from torch import nn

from geosave.ml.torch.typing import Image


class PixelClassifier(nn.Module):
    """Produce one logit per class and pixel."""

    inputs = ("image",)
    outputs = ("logits",)

    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()

        self.classifier = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    def forward(self, image: Image) -> torch.Tensor:
        return self.classifier(image)
```

Check the interface with a small batch before opening any rasters. One
chip has four input bands and two output bands of logits on the same grid.

```python title="In a notebook at the workspace root"
import torch

from geosave.ml.torch import ModelChain
from geosave.ml.torch.tasks.segmentation.supervised import SemSegModule

model = ModelChain.from_config({
    "network": {
        "class_path": "modules.pixel.PixelClassifier",
        "init_args": {"in_channels": 4, "num_classes": 2},
    },
})

logits = model(image=torch.rand(2, 4, 224, 224))
assert logits.shape == (2, 2, 224, 224)

module = SemSegModule(model, num_classes=2, nodata=255)
```

### Fit the custom model

Use the [workspace table](training-data.md#build-the-table) for one
training step. The preprocessor selects the four bands, decodes them and
stacks them under the name `image` that `PixelClassifier.forward` expects.

```python title="In the same notebook with data/table.csv"
import lightning as L

import geosave as gs
from geosave.ml import MaskAndScale, SelectBands, Stack
from geosave.ml.torch.tasks.segmentation.supervised import SemSegDataModule

bands = ["B02", "B03", "B04", "B08"]
data = SemSegDataModule(
    "data/table.csv",
    raster_columns=["image"],
    class_map={0: "background", 1: "target"},
    nodata=255,
    preprocessing_steps=[
        SelectBands(bands, targets=["image"]),
        MaskAndScale(targets=["image"]),
        Stack(inputs=["image"], output="image", dtype="float32"),
    ],
    chipping=gs.Chipping(224),
    batch_size=2,
)

trainer = L.Trainer(
    accelerator="cpu", max_steps=1, logger=False, enable_checkpointing=False
)
trainer.fit(module, datamodule=data)
```

The resulting [pipeline](#check-the-release) accepts supplied images.
For region prediction, set the [product on the raster input](train.md#choose-what-the-release-can-do).
If you add another pixel input, provide a named raster for it. A context
annotation such as `Centroid[torch.Tensor]` selects a reader that derives
the value from the chip.

For an encoder, decoder and head, see [compose a chain](models.md#compose-a-chain)
or [the custom model notebook](../examples.md).
Use `ModelChain.from_config` for a model you plan to release. A chain built
directly from module instances lacks the constructor configuration to
recreate them. A `class_path` imports a class directly. A custom registered
name requires the registration code to run before loading the chain.

## Develop a training method

First check whether the existing configuration already covers the change.
You can select a loss, optimizer, parameter groups, metrics and augmentations
without writing a new training class.

For a change to the training step, keep the [built-in DataModule](training-data.md)
and inspect the batch it provides.

| Batch value | Meaning for supervised segmentation |
| --- | --- |
| `pixels` | A tensor per named model input. A single image has shape `(batch, band, y, x)`. |
| `context` | Tensors for the model's other named inputs, such as location or day of year. |
| `target` | Integer class IDs with shape `(batch, y, x)`, including nodata. |
| `chip_indexes` | Locations in the dataset's chipper used to merge logits during evaluation. |

For example, train on each image and its horizontal reflection, averaging
the two losses. This doubles the forward passes per training batch. It
leaves validation, test and inference unchanged. The example assumes a
single `image` input and a task whose labels remain valid under reflection.

Create `training/__init__.py` and save the following class.

```python title="training/module.py"
from geosave.ml.torch.tasks.segmentation.supervised import SemSegModule


class LandcoverModule(SemSegModule):
    """Train on both orientations of every labelled image."""

    def training_step(self, batch, batch_idx):
        pixels, context, target, _ = batch
        image = pixels["image"]

        logits = self(image=image, **context)
        reflected = self(image=image.flip(-1), **context)

        loss = self.criterion(logits, target)
        reflected_loss = self.criterion(reflected, target.flip(-1))
        mean_loss = (loss + reflected_loss) / 2

        self.train_metrics.update(logits, target)
        self.log("train_loss", mean_loss, prog_bar=True)

        return mean_loss
```

Copy `configs/supervised.yaml` to `configs/landcover.yaml` and change
`model.class_path` to `training.module.LandcoverModule`. Keep the original
`model.init_args` and `data` section. Remove the random horizontal flip from
`data.init_args.augmentations` if you want just the paired reflections.

```bash
python main.py fit --config configs/landcover.yaml --print_config
python main.py fit --config configs/landcover.yaml
```

Restore this checkpoint with `LandcoverModule.load_from_checkpoint`.
The release uses `module.model`, so the additional training step stays in
the workspace.

## Change how data reaches the model

If your files can be described by the [training table](training-data.md),
start by setting the column names or target remapping. For a different
sample or split structure, implement a Dataset and Lightning DataModule in
`training/` and point `data.class_path` at the DataModule.

When reusing `SemSegModule`, preserve the four batch values above. Each
batch passed to `training_step` needs at least one labelled pixel after
augmentation.
The module's `num_classes` and `nodata` must agree with the DataModule's
class map and nodata. The model must return a floating tensor shaped
`(batch, class, y, x)` on the chip grid.

For direct Python calls, `SemSegDataset` reads nodata from its predictor.
Omit the former `nodata` argument on the Dataset. Keep it on the DataModule
and LightningModule. Without a remap, the Dataset passes class IDs through
as supplied. Check their range when preparing the target files.

The [FixMatch](train.md#train-with-fixmatch) training batch keeps that
four-value tuple under `batch["labeled"]`. The unlabelled loader supplies
`pixels`, `context` and chip indexes. Pass the pixel and context mappings
separately to `augment_views(pixels, context, augmenter, strong_augmenter)`.
The result under `batch["unlabeled"]` contains `weak` and `strong` mappings,
each ready to pass to the model as keyword arguments.

The validation and test hooks each create a fresh merger with
`data.predictor.create_merger(dataset.chipper, store=None)`. The Dataset is
`data.val_dataset` or `data.test_dataset` for the respective split.
When `merger.add(chip_index, chip_logits)` returns a source index, the
hook pairs `merger.merge(source_index)` with `dataset.read_target(source_index)`.
Each complete, labelled source contributes once to the metrics. Validation
also logs its loss. Before reporting scores, the hooks call
`merger.check_complete()` to verify that all chips arrived.

If you replace the DataModule, preserve these Dataset and predictor
operations or supply your own evaluation hooks. A complete evaluation
requires every chip exactly once and at least one labelled pixel.

## Check the release

Keep the processing that users will need for prediction in the pipeline.
Training-only operations such as random augmentation stay in training.
Build the [release](release.md) with `data.create_pipeline(module.model)`
when reusing the segmentation DataModule.

```python title="After fitting the custom model"
pipeline = data.create_pipeline(module.model)
pipeline.save_pretrained("pixel-classifier")
```

In a fresh Python process with your custom model and stage packages
installed, load the release and [predict on a held-out image](release.md#check-a-held-out-prediction).
Use `Pipeline.from_pretrained("pixel-classifier")` for this example.
Compare the grid, class values and class legend with the original pipeline's prediction
for that image. The recipient should be able to run it without your
training table or checkpoint.
