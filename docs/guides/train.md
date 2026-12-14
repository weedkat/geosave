# Train

Train a model to classify an image, map land cover or estimate a measurement
at each pixel. Save the model and its input preparation together as a
prediction pipeline. Install the
[`ml` extra](../get-started/install.md#extras) and choose a starting point.

| What you have | Where to start | Result |
| --- | --- | --- |
| No training data yet | [Train on the sample pair](#train-on-the-sample-pair) in Python | A local `sample-pipeline/` and a prediction on the image grid |
| Your own images and labels | [Create a workspace](#create-a-workspace) and run the YAML config | A checkpoint, test scores and a `landcover-s2/` release |
| Images and measured quantities | [Train a regression model](#train-a-regression-model) | A map of continuous estimates such as canopy height |
| One class ID per image or image series | [Train an image classifier](#train-an-image-classifier) | A class and confidence for each sample |
| Unlabelled imagery | [Pretrain an encoder](#pretrain-an-encoder) | Encoder weights to reuse in a downstream task |
| A training checkpoint | [Predict and release](#predict-and-release) | A pipeline you can share without the training files |

## Choose a task and method

Semantic segmentation predicts one class per pixel. Choose the training
method based on the data you have. Supervised training uses paired images
and targets. [FixMatch](#train-with-fixmatch) also uses images without targets.
Both methods produce the same kind of segmentation pipeline.

For measurements such as canopy height, [supervised regression](#train-a-regression-model)
predicts one value per variable at each pixel. For a single label covering
the entire image, use [supervised classification](#train-an-image-classifier). See the
[task packages](../reference/tasks.md) for the Python classes for each method.

To build your own method or model, see [Develop](develop.md).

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
above and stacks them into a single model input named `image`. It cuts
the image and labels together into four 128 × 128 chips.

```python
from geosave.ml import MaskAndScale, SelectBands, Stack
from geosave.ml.torch.tasks.segmentation.supervised import SemSegDataModule

data = SemSegDataModule(
    "pair.csv",
    raster_columns=["image"],
    class_map=class_map,
    nodata=255,
    preprocessing_steps=[
        SelectBands(bands, targets=["image"]),
        MaskAndScale(targets=["image"]),
        Stack(inputs=["image"], output="image", dtype="float32"),
    ],
    chipping=gs.Chipping(128),
    batch_size=4,
)
```

Fit a small network for one batch. This run checks that the data and model
work together. It has no validation split and cannot measure accuracy.

```python
import lightning as L

from geosave.ml.torch.tasks.segmentation.supervised import (
    EncoderDecoderConfig,
    SemSegModule,
)

L.seed_everything(0)
network = EncoderDecoderConfig("small_cnn", "unet", in_channels=4, input_size=128)
module = SemSegModule(network, num_classes=len(class_map), nodata=255)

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
from geosave.ml import Pipeline, PipelineData

pipeline = data.create_pipeline(module.model)
pipeline.save_pretrained("sample-pipeline")

released = Pipeline.from_pretrained("sample-pipeline")
result = released(PipelineData(rasters={"image": image}), device="cpu")
class_ids = result.prediction["class_id"]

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

## Create a workspace

Start a separate project for your own data. The segmentation example
uses two classes and a Sentinel-2 product that can also fetch new imagery.

```bash
geosave create landcover
cd landcover
```

The workspace starts with a launcher, a README and three empty folders.
Choose the method in an experiment config. Set `model.class_path` and
`data.class_path` to the Lightning module and DataModule from the same
method package.

```text
landcover/
├── main.py
├── configs/          save the YAML below as supervised.yaml
├── data/             put your imagery, targets and table here
└── artifacts/        checkpoints and logs go here
```

## The table

`SemSegDataModule` reads a CSV or Parquet table. Each row pairs
[one temporal sample](training-data.md#pair-a-time-series-with-a-target)
with one target on the same grid. Here the sample is a single image.
Paths are relative to the table, so the first image below lives at
`data/train/scene_a.tif`. The `split` column assigns each pair to training,
validation or testing. [Training data](training-data.md) shows how to build
this table from your files and check a pair.

```text title="data/table.csv"
image,target,split
train/scene_a.tif,train/scene_a_target.tif,train
train/scene_b.tif,train/scene_b_target.tif,train
val/scene_c.tif,val/scene_c_target.tif,val
test/scene_d.tif,test/scene_d_target.tif,test
```

## The config

Save the following as `configs/supervised.yaml`. The `model` section chooses
the network, loss, optimizer and metrics. The `data` section defines the
training inputs and the stages that accompany the trained model.

This example expects Sentinel-2 L2A bands `B02`, `B03`, `B04` and `B08` in
each image and class IDs `0` and `1` in each target. Unlabelled pixels have
value `255`. The first run downloads the pretrained DINOv3 weights unless
they are already cached.

```yaml title="configs/supervised.yaml"
seed_everything: 0
trainer:
  logger:
    class_path: lightning.pytorch.loggers.TensorBoardLogger
    init_args: {save_dir: artifacts, name: segmentation-supervised}
  devices: 1
  max_steps: 16  # increase for a full fit
  log_every_n_steps: 1
  callbacks:
  - class_path: lightning.pytorch.callbacks.ModelCheckpoint
    init_args:
      save_top_k: 0
      save_last: true
  - class_path: lightning.pytorch.callbacks.LearningRateMonitor
    init_args:
      logging_interval: epoch
  - class_path: lightning.pytorch.callbacks.RichProgressBar

model:
  class_path: geosave.ml.torch.tasks.segmentation.supervised.SemSegModule
  init_args:
    # encoder -> decoder -> segmentation head
    model:
      encoder: dinov3
      decoder: dpt
      encoder_weights: vit_small_patch16_dinov3.lvd1689m
      pretrained: true
      in_channels: 4
      input_size: 224
    num_classes: 2   # one logit band per class of data.class_map
    nodata: 255      # data.nodata: target pixels the loss and metrics skip
    optimizer:
      class_path: torch.optim.AdamW
      init_args:
        lr: 0.001
        weight_decay: 0.01
    param_groups:
    - params: encoder.*
      lr: 0.0001
    metrics:
      - iou_macro
      - f1_macro

data:
  class_path: geosave.ml.torch.tasks.segmentation.supervised.SemSegDataModule
  init_args:
    table: data/table.csv
    raster_columns: [image]
    nodata: 255
    class_map: {0: background, 1: target}
    ingestor:
      products:
        image:
          class_path: geosave.geodata.products.Sentinel2L2A
          init_args: {bands: [B02, B03, B04, B08]}
    preprocessing_steps:
      - class_path: geosave.ml.SelectBands
        init_args: {targets: [image], bands: [B02, B03, B04, B08]}
      - class_path: geosave.ml.MaskAndScale
        init_args: {targets: [image]}
      - class_path: geosave.ml.Stack
        init_args: {inputs: [image], output: image, dtype: float32}
    chipping: {size: 224, overlap: 0.25, window: hann}
    batch_size: 8
    num_workers: 4
    augmentations:
    - name: RandomHorizontalFlip
      init_args:
        p: 0.5
    - name: RandomVerticalFlip
      init_args:
        p: 0.5
    publisher:
      class_path: geosave.ml.CogPublisher
```

### Match the config to your files

For existing configs and checkpoints, see [Update older configurations](release.md#update-older-configurations).

| Check | What to set |
| --- | --- |
| Source names | Each entry in `raster_columns` names a table column. Use the same key under `ingestor.products` to acquire missing files by region, here `image`. |
| Model inputs | `SelectBands` sets the channel order, `MaskAndScale` converts stored values to reflectance, and `Stack` produces the model's `image` input. Keep `in_channels` equal to the band count and `input_size` equal to the chip size. |
| Target classes | Use consecutive `class_map` keys starting at zero. Set `num_classes` to their count. Set the same `nodata` in both sections, outside those keys. The loss and metrics ignore it. |
| Target codes | If the file stores other codes, add `remap` under `data.init_args`. For example, `remap: {0: 255, 1: 0, 2: 0, 3: 1}` marks 0 unlabelled, merges 1 and 2 into background and assigns 3 to the target class. |

The example lists bands in Sentinel-2 number order. To match DINOv3's
pretrained RGB channels, choose `bands: [B04, B03, B02, B08]` before
training. Keep the trained order for every later prediction.

[Decoding](../concepts/metadata.md#declaring-and-decoding-values) turns
missing measurements into NaN. If your images have gaps, add a
`geosave.ml.FillMissing` step before `Stack` with a value appropriate for
your model. The target's `nodata` setting only applies to class IDs.

To [inspect each preprocessing step](preprocessing.md#which-keys-change),
run the recipe on a single row before training. Check the grids, channel
order and dtypes of the resulting model inputs.

You can omit `preprocessing_steps` when each named raster already contains the
model input in the right band order and units. Chips reach the model as
float32 values. Converting to float32 alone preserves raw digital numbers.

The encoder and decoder are selected by registered name. The training
config passes `encoder_weights` to the encoder as `weights`. Use
`encoder_args` and `decoder_args` for additional options. See [Models](models.md)
for available combinations and how to build a chain in Python.

### Choose what the release can do

Training opens each row's `image` file. When a user supplies a region,
the released pipeline loads the configured Sentinel-2 product. Both paths
use the same band selection and decoding. Leave supplied-only rasters out of
`products`. Omit `ingestor` entirely if every raster comes from a file.

Keep `publisher` to let users write dated predictions as Cloud Optimized
GeoTIFFs and a STAC catalog. Publishing is an explicit call. Omit this
section if users only need the prediction Dataset.

## Fit and test

Run from the workspace root. The first command prints the parsed
configuration. It does not open your rasters. [Check a pair](training-data.md#check-a-pair)
before the second command trains for up to 16 steps. Increase `max_steps`
for a full run.

```bash
python main.py fit --config configs/supervised.yaml --print_config
python main.py fit --config configs/supervised.yaml
```

Training shuffles chips and cuts, pads and augments each target with its
image. Use `reflect`, `edge` or `wrap` for padding. Constant padding would
assign a class to padded target pixels. Set `num_workers: 0` to load batches
in the main process.

The loss and metrics ignore nodata pixels. If a whole training batch contains
only nodata after augmentation, the DataModule stops training and reports
the chip indexes. Check the target files, class mapping and augmentations.

Validation and test merge chip logits onto the original grid before scoring
each complete target. Each labelled pixel counts once.
Validation loss gives equal weight to each source with labelled pixels.
An evaluation with no labelled pixels raises an error.

Use one device and the full evaluation split. Each chip must arrive exactly
once. Lightning's preliminary sanity check can use a few batches without
reporting a score. The released pipeline uses the same chip size, overlap
and merge window. The model scores here precede any confidence thresholds
or cloud masking applied to the released maps.

Each run writes TensorBoard logs and checkpoints under
`artifacts/segmentation-supervised/version_N/`. Use your run's version for
the held-out test split. With this config, the test command reports
`test_iou_macro` and `test_f1_macro`.

```bash
python main.py test --config configs/supervised.yaml \
    --ckpt_path artifacts/segmentation-supervised/version_0/checkpoints/last.ckpt
```

To log to MLflow, select `lightning.pytorch.loggers.MLFlowLogger` under
`trainer.logger` and install the `mlflow` extra. The logger reads
`MLFLOW_TRACKING_URI`.

### Compare model accuracy with map coverage

Suppose two 2×2 chips overlap in the middle column. The left chip predicts
logits `(2, 0)` everywhere and the right predicts `(0, 4)`. With a boxcar
window, the middle column averages to `(1, 2)`. Class 1 wins with probability
0.73, below a release threshold of 0.8 for that class.

```text
Target       Merged classes    Released map (255 is nodata)
0  1    1    0  1  1           0  255  1
0  0  255    0  1  1           0  255  1
```

The model gets four of five labelled pixels right. The map gets all three
retained labelled pixels right, but withholds two, including the mistake.
When evaluating a published map, report both **accuracy on retained labelled
pixels** (3/3) and **coverage of labelled pixels** (3/5).

## Train with FixMatch

Keep the labelled table, including the validation and test splits. Add a
second CSV or Parquet table containing training imagery with the same
`raster_columns`. Paths are relative to this second table. Keep validation
and test areas out of it.

```text title="data/unlabeled.csv"
image
extra/scene_e.tif
extra/scene_f.tif
```

Copy `configs/supervised.yaml` to `configs/fixmatch.yaml`. Change the
logger name to `segmentation-fixmatch`. Replace both class paths and add
the following settings to the existing `init_args` sections. Keep the
model, labelled table, class map and pipeline settings from the original.

```yaml title="Changes for configs/fixmatch.yaml"
model:
  class_path: geosave.ml.torch.tasks.segmentation.fixmatch.SemSegModule
  init_args:
    confidence: 0.95
    unlabeled_weight: 1.0
data:
  class_path: geosave.ml.torch.tasks.segmentation.fixmatch.SemSegDataModule
  init_args:
    unlabeled_table: data/unlabeled.csv
    strong_augmentations:
    - name: RandomGaussianNoise
      init_args: {std: 0.02, p: 1.0}
```

Each training step reads a batch from each table. Lightning cycles the
shorter loader. The two loaders use the same batch size, input preparation
and chipping settings. The noise example assumes reflectance inputs.

The DataModule applies `augmentations` once to make a weak view of each
unlabelled chip. It applies `strong_augmentations` to that view, keeping
the pixels aligned and the date and location unchanged. Choose intensity
changes for the strong view. Put flips and other spatial changes in
`augmentations`.

The model's most likely class on the weak view becomes a pseudo-label
where its probability reaches `confidence`. The strong view learns from
those pixels. The loss averages over the full chip grid, so a batch with
no confident pixels contributes only its supervised loss. This follows
the [FixMatch objective](https://arxiv.org/abs/2001.07685) applied per pixel.

```bash
python main.py fit --config configs/fixmatch.yaml
```

Track the fraction of accepted pixels in `train_confident`. The combined
`train_loss` adds `train_labeled_loss` and `unlabeled_weight` times
`train_unlabeled_loss`. Scores use labelled targets only. Prediction
`thresholds` remain independent of training `confidence`.

## Train a regression model

For a continuous quantity such as canopy height, use the same
[workspace](#create-a-workspace) and table layout. Each target file holds
one named band per measured quantity on the prepared image grid. Use the
same ordered `variables` on the model and DataModule. GeoSave selects
target bands by name and decodes their nodata, scale and offset.

This example uses two image bands, `red` and `nir`, and a target band
named `height` measured in metres. The paths are relative to the table.

```text title="data/measurements.csv"
image,target,split
train/image.tif,train/height.tif,train
val/image.tif,val/height.tif,val
test/image.tif,test/height.tif,test
```

```yaml title="configs/regression.yaml"
seed_everything: 0
trainer:
  accelerator: cpu
  max_epochs: 1
  logger:
    class_path: lightning.pytorch.loggers.CSVLogger
    init_args: {save_dir: artifacts, name: height}
  callbacks:
    - class_path: lightning.pytorch.callbacks.ModelCheckpoint
      init_args: {save_last: true, save_top_k: 0}
model:
  class_path: geosave.ml.torch.tasks.regression.supervised.RegressionModule
  init_args:
    model: {encoder: small_cnn, decoder: unet, in_channels: 2, input_size: 64}
    variables: [height]
data:
  class_path: geosave.ml.torch.tasks.regression.supervised.RegressionDataModule
  init_args:
    table: data/measurements.csv
    raster_columns: [image]
    variables: [height]
    units: [m]
    preprocessing_steps:
      - class_path: geosave.ml.SelectBands
        init_args: {targets: [image], bands: [red, nir]}
      - class_path: geosave.ml.MaskAndScale
        init_args: {targets: [image]}
    chipping: {size: 64, overlap: 16}
    batch_size: 2
```

Use the version directory from your training run for the test checkpoint.

```bash
python main.py fit --config configs/regression.yaml
python main.py test --config configs/regression.yaml \
    --ckpt_path artifacts/height/version_0/checkpoints/last.ckpt
```

The default loss is mean squared error. Missing target entries are excluded
individually. Every training batch needs at least one finite measurement.
Validation and test merge estimates before scoring the original grid, so
overlapping chips count each measurement once. Validation loss weights
each measured raster equally.

MAE, RMSE and R² pool finite measurements across the selected variables.
Use comparable scales and units when training several variables together.
`units` describes the output values without converting them.

To release the model, import `RegressionModule` and `RegressionDataModule`
from `geosave.ml.torch.tasks.regression.supervised`. Restore them from
the same checkpoint using the pattern below. This example's
pipeline accepts supplied imagery and returns `prediction["height"]`.

## Train an image classifier

Use one row per labelled area. The integer `target` describes the entire
area across all the input rasters in that row. Prepare the images at the
intended model size. Classification keeps the full image and requires
matching input shapes within a batch.

This [workspace](#create-a-workspace) example combines a radar band and
two optical bands on the same 64 × 64 grid. The two files in each pair
have matching dates or are both timeless. Paths are relative to the CSV.

```text title="data/areas.csv"
s1,s2,target,split
train/a-radar.tif,train/a-optical.tif,0,train
train/b-radar.tif,train/b-optical.tif,1,train
val/c-radar.tif,val/c-optical.tif,0,val
val/d-radar.tif,val/d-optical.tif,1,val
test/e-radar.tif,test/e-optical.tif,0,test
test/f-radar.tif,test/f-optical.tif,1,test
```

The preprocessor selects each sensor's bands. `Stack` builds the model's
`image` input in the order `vv`, `red`, `nir`. The classification head pools
the encoder features and produces two logits per area.

```yaml title="configs/classification.yaml"
seed_everything: 0
trainer:
  accelerator: cpu
  max_epochs: 1
  log_every_n_steps: 1
  logger:
    class_path: lightning.pytorch.loggers.CSVLogger
    init_args: {save_dir: artifacts, name: areas}
  callbacks:
    - class_path: lightning.pytorch.callbacks.ModelCheckpoint
      init_args: {save_last: true, save_top_k: 0}
model:
  class_path: geosave.ml.torch.tasks.classification.supervised.ClassificationModule
  init_args:
    model: {encoder: small_cnn, in_channels: 3, input_size: 64}
    num_classes: 2
data:
  class_path: geosave.ml.torch.tasks.classification.supervised.ClassificationDataModule
  init_args:
    table: data/areas.csv
    raster_columns: [s1, s2]
    class_map: {0: forest, 1: cropland}
    preprocessing_steps:
      - class_path: geosave.ml.SelectBands
        init_args: {targets: [s1], bands: [vv]}
      - class_path: geosave.ml.SelectBands
        init_args: {targets: [s2], bands: [red, nir]}
      - class_path: geosave.ml.MaskAndScale
        init_args: {targets: [s1, s2]}
      - class_path: geosave.ml.Stack
        init_args: {inputs: [s1, s2], output: image, dtype: float32}
    batch_size: 2
```

Use your training run's version directory for testing and release. This
one-batch example checks the workflow. Use representative independent
areas in each split to measure accuracy.

```bash
python main.py fit --config configs/classification.yaml
python main.py test --config configs/classification.yaml \
    --ckpt_path artifacts/areas/version_0/checkpoints/last.ckpt
```

```python title="Release and classify a pair"
import geosave as gs
from geosave.ml import Pipeline, PipelineData
from geosave.ml.torch.tasks.classification.supervised import (
    ClassificationDataModule,
    ClassificationModule,
)

checkpoint = "artifacts/areas/version_0/checkpoints/last.ckpt"
module = ClassificationModule.load_from_checkpoint(checkpoint, weights_only=False)
data = ClassificationDataModule.load_from_checkpoint(checkpoint, weights_only=False)
pipeline = data.create_pipeline(module.model)
pipeline.save_pretrained("area-classifier")

released = Pipeline.from_pretrained("area-classifier")
inputs = PipelineData(rasters={
    "s1": gs.open_raster("data/test/e-radar.tif"),
    "s2": gs.open_raster("data/test/e-optical.tif"),
})
prediction = released(inputs, device="cpu").prediction
print(prediction[["class_id", "class_name", "confidence"]])
prediction.gs.to_geoparquet("areas.parquet")
```

The prediction is a GeoDataFrame. Each row describes the whole prepared
grid as a polygon in its original CRS. `confidence` is the winning class's
softmax probability. Dated samples include `start_datetime` and `end_datetime`.
Training requires exactly one temporal sample per row. A series can form
one sample with `sampling` and an encoder that accepts several frames.

## Pretrain an encoder

Masked image modelling (MIM) teaches an encoder to reconstruct hidden
parts of an image. Start with a [workspace](#create-a-workspace). Each
row names imagery and its split. The target comes from the image itself.

```text title="data/images.csv"
image,split
train/image.tif,train
val/image.tif,val
test/image.tif,test
```

This example prepares two bands in the order `red`, `nir`. Each 64×64
chip contains 16 patches of 16×16 pixels. The DataModule replaces eight
patches with zeros across both bands. The regression head predicts both
bands, and the loss measures mean absolute error only at hidden pixels.

```yaml title="configs/mim.yaml"
seed_everything: 0
trainer:
  accelerator: cpu
  max_epochs: 1
  logger:
    class_path: lightning.pytorch.loggers.CSVLogger
    init_args: {save_dir: artifacts, name: mim}
  callbacks:
    - class_path: lightning.pytorch.callbacks.ModelCheckpoint
      init_args: {save_last: true, save_top_k: 0}
model:
  class_path: geosave.ml.torch.tasks.pretraining.mim.MIMModule
  init_args:
    model: {encoder: small_cnn, decoder: unet, in_channels: 2, input_size: 64}
    variables: [red, nir]
data:
  class_path: geosave.ml.torch.tasks.pretraining.mim.MIMDataModule
  init_args:
    table: data/images.csv
    raster_columns: [image]
    variables: [red, nir]
    preprocessing_steps:
      - class_path: geosave.ml.SelectBands
        init_args: {targets: [image], bands: [red, nir]}
      - class_path: geosave.ml.MaskAndScale
        init_args: {targets: [image]}
    reconstruct: image
    chipping: {size: 64}
    patch_size: 16
    mask_ratio: 0.5
    batch_size: 2
```

```bash
python main.py fit --config configs/mim.yaml
python main.py test --config configs/mim.yaml \
    --ckpt_path artifacts/mim/version_0/checkpoints/last.ckpt
```

Choose a patch size and ratio that leave at least one visible patch
and one hidden patch. Supply finite values after preprocessing. Training
draws new masks after augmentation. Validation and test use a repeatable
mask per chip and score each chip separately. Overlapping chips can
therefore score the same location more than once.

For a chain with separate `s1` and `s2` inputs, set `reconstruct: s2` to
leave the radar input visible. For a series, one mask covers all dates.
Give each band of each date a distinct name in `variables`, in the order
the prepared tensor supplies them. The model must accept that series and
return one channel per band and date.

### Transfer the encoder to segmentation

Use the same encoder architecture, band order and preprocessing for
fine-tuning. Load the encoder weights from your own training checkpoint.
The segmentation decoder and class head start with their own weights.

```python title="Initialize a two-band segmenter"
from geosave.ml.torch.tasks.pretraining.mim import MIMModule
from geosave.ml.torch.tasks.segmentation.supervised import (
    EncoderDecoderConfig,
    SemSegModule,
)

checkpoint = "artifacts/mim/version_0/checkpoints/last.ckpt"
pretrained = MIMModule.load_from_checkpoint(checkpoint, weights_only=False)

config = EncoderDecoderConfig("small_cnn", "unet", in_channels=2, input_size=64)
segmenter = SemSegModule(config, num_classes=3, nodata=255)
encoder = segmenter.model.get_submodule("encoder")
encoder.load_state_dict(pretrained.model.get_submodule("encoder").state_dict())
```

Pass `segmenter` to `trainer.fit` with labelled segmentation data. To
inspect reconstructions separately, restore `MIMDataModule` from the same
checkpoint and call `data.create_pipeline(pretrained.model)`. That pipeline
uses the prepared imagery directly and returns one raster variable per
reconstructed channel. Random masking belongs to pretraining.

## Predict and release

Restore both objects from your training checkpoint. The DataModule pairs
the trained model with its ingestor, preprocessor, predictor and publisher.
You can save this pipeline without reopening the training table or imagery.
For FixMatch, import both classes from
`geosave.ml.torch.tasks.segmentation.fixmatch` and use the checkpoint under
`artifacts/segmentation-fixmatch/`.

```python title="In the segmentation workspace, after training"
from geosave.ml.torch.tasks.segmentation.supervised import SemSegDataModule, SemSegModule

checkpoint = "artifacts/segmentation-supervised/version_0/checkpoints/last.ckpt"

module = SemSegModule.load_from_checkpoint(checkpoint, weights_only=False)
data = SemSegDataModule.load_from_checkpoint(checkpoint, weights_only=False)

pipeline = data.create_pipeline(module.model)
pipeline.save_pretrained("landcover-s2")
```

Run the release on [a new region or your own rasters](pipeline.md).
The [Release guide](release.md) covers sharing the pipeline and reusing
its model.
