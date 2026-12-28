# Training tasks

| Method | Training samples | Configuration |
| --- | --- | --- |
| [Supervised segmentation](#segmentationsupervised) | Image and integer class raster | [Supervised](../examples/supervised.yaml) · [Dynamic World](../examples/quickstart.yaml) |
| [FixMatch](#segmentationfixmatch) | Labelled pairs plus unlabelled imagery | [FixMatch](../examples/fixmatch.yaml) |
| [Supervised regression](#regressionsupervised) | Image and continuous measurements | [Regression](../examples/regression.yaml) |

[Classification](#classificationsupervised) and [masked image modelling](#pretrainingmim)
have no built-in training loader.
You can still [run a classification release](ml.md#classification).

## Shared raster contract

```text
training     row → open files → preprocess → GeoTensors → random crop → loss
evaluation   row → open files → preprocess → all chips → merge → score
```

Each [table row](../guides/training-data.md#build-the-table) names the raster
columns and a separate target on the prepared grid. Paths are relative to
the table. The Dataset opens the files directly. The released pipeline uses
`products` for regional prediction.

| Stage | Dataset contract |
| --- | --- |
| Training | One paired random square per row. Each source must fit `chip_size`. |
| Segmentation validation and test | Load one complete row and its target. The LightningModule batches chips on the model device. |
| Regression validation and test | Return `(images, index)` with named GeoTensors and expose `chipper` and `targets` in source order. |
| Evaluation | Merge all chips for a source before scoring. Count each measurement once. |

Use one process and the complete evaluation split. The merger checks that
each chip arrived exactly once. The preliminary sanity check may use fewer
batches. Validation loss weights each source with valid targets equally.

For custom files, override `open_inputs(paths)` or `open_target(path)`.
For supervised segmentation and FixMatch, pass your `SemSegDataset` subclass
as `dataset_cls`. Training sets `crop_size=chip_size`. Validation and testing
use `crop_size=None` to read complete rows. Regression uses separate
`train_dataset_cls` and `eval_dataset_cls` arguments.

## Segmentation calibration

Use the same [threshold calibration workflow](ml.md#calibrate-class-thresholds)
after supervised or FixMatch training. The saved pipeline uses the selected
thresholds during prediction.

::: geosave.ml.torch.tasks.segmentation.ThresholdCalibrator
    options:
      heading_level: 3

::: geosave.ml.torch.tasks.segmentation.iou
    options:
      heading_level: 3

::: geosave.ml.torch.tasks.segmentation.f1
    options:
      heading_level: 3

## segmentation/supervised

[`SemSegModule`](#geosave.ml.torch.tasks.segmentation.supervised.SemSegModule) ·
[`SemSegDataModule`](#geosave.ml.torch.tasks.segmentation.supervised.SemSegDataModule)

```yaml title="Example fields under data.init_args"
class_map: {0: background, 1: target}
nodata: 255
remap: {0: 255, 1: 0, 2: 0, 3: 1}
```

Map every observed source code when remapping. Class IDs start at zero
and are consecutive. Set `num_classes` on both the network and training
module to the class count. The module and DataModule must agree on
`nodata`, which lies outside the class IDs.

| Training batch | Shape for one date |
| --- | --- |
| `images` | TensorDict of named GeoTensors, each with a tensor shaped `(batch, band, y, x)` |
| `target` | Integer IDs `(batch, y, x)` |
| Model result | Floating logits `(batch, class, y, x)` |

All labelled splits use [`SemSegDataset`](#geosave.ml.torch.tasks.segmentation.supervised.SemSegDataset).
Training sets `crop_size=chip_size` to sample one aligned window before collation.
Prepare each row on a common grid. Models receive named GeoTensors
during training and pipeline inference.
Validation and testing load one row at a time. `batch_size` limits the
number of chips per forward pass. The complete row, target, chip batch
and merged logits must fit in device memory.
After augmentation each training batch needs at least one labelled pixel.
Loss and metrics ignore nodata. Validation and test use merged logits.

### Accuracy and coverage

`data.init_args.thresholds` sets the [pipeline's class cutoffs](ml.md#segmentation).
It leaves evaluation metrics unchanged. With a cutoff of 0.8, suppose
the middle column wins with probability 0.73 and all other winners pass.

```text
Target       Merged classes    Application map (255 is nodata)
0  1    1    0  1  1           0  255  1
0  0  255    0  1  1           0  255  1
```

The model gets four of five labelled pixels right. The map gets all three
retained labelled pixels right, but withholds two, including the mistake.
When evaluating a published map, report both **accuracy on retained labelled
pixels** (3/3) and **coverage of labelled pixels** (3/5).

[Calibrate thresholds](ml.md#calibrate-class-thresholds) on the validation
split. Keep the test split independent of cutoff selection.

::: geosave.ml.torch.tasks.segmentation.supervised
    options:
      show_root_heading: false
      show_submodules: false
      heading_level: 3

## segmentation/fixmatch

[`SemSegModule`](#geosave.ml.torch.tasks.segmentation.fixmatch.SemSegModule) ·
[`SemSegDataModule`](#geosave.ml.torch.tasks.segmentation.fixmatch.SemSegDataModule) ·
[`UnlabeledDataset`](#geosave.ml.torch.tasks.segmentation.fixmatch.UnlabeledDataset)

Keep the labelled table, including the validation and test splits. Add a
second CSV or Parquet table containing training imagery with the same
`raster_columns`. Paths are relative to this second table. Keep validation
and test areas out of it.

```text title="data/unlabeled.csv"
image
extra/scene_e.tif
extra/scene_f.tif
```

```text
labelled crop    → supervised loss
unlabelled crop  → weak view → pseudo-labels
                 → strong view + accepted labels → unlabelled loss
```

`batch["labeled"]` holds the supervised tuple. `batch["unlabeled"]`
holds `weak` and `strong` mappings ready to pass to the model.

Each training step reads a batch from each table. Lightning cycles the
shorter loader. The two loaders use the same batch size, input preparation
and random crop size. The noise level in [fixmatch.yaml](../examples/fixmatch.yaml) assumes reflectance inputs.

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

Track the fraction of accepted pixels in `train_confident`. The combined
`train_loss_step` adds `train_labeled_loss` and `unlabeled_weight` times
`train_unlabeled_loss`. Scores use labelled targets only. The training
`confidence` setting affects pseudo-labels only.
The released [segmentation pipeline](ml.md#segmentation) uses `thresholds`
independently of this training rule.

::: geosave.ml.torch.tasks.segmentation.fixmatch
    options:
      show_root_heading: false
      show_submodules: false
      heading_level: 3

## regression/supervised

[`RegressionModule`](#geosave.ml.torch.tasks.regression.supervised.RegressionModule) ·
[`RegressionDataModule`](#geosave.ml.torch.tasks.regression.supervised.RegressionDataModule)

For a continuous quantity such as canopy height, use the same
[workspace](../guides/train.md#create-a-workspace) and table layout. Each target file holds
one named band per measured quantity on the prepared image grid. Use the
same ordered `variables` on the LightningModule and DataModule. Set the
network’s `out_channels` to the number of target bands. GeoSave selects
target bands by name and decodes their nodata, scale and offset.

This example uses two image bands, `red` and `nir`, and a target band
named `height` measured in metres. The paths are relative to the table.

```text title="data/measurements.csv"
image,target,split
train/image.tif,train/height.tif,train
val/image.tif,val/height.tif,val
test/image.tif,test/height.tif,test
```

The default datasets are `RandomRegressionDataset` and `RegressionDataset`.
Training samples one random crop per row, aligned to every target band.
The default loss is mean squared error. Missing target entries are excluded
individually. Every training batch needs at least one finite measurement.
Validation and test merge estimates before scoring the original grid, so
overlapping chips count each measurement once. Validation loss weights
each measured raster equally.

MAE, RMSE and R² pool finite measurements across the selected variables.
Use comparable scales and units when training several variables together.
`units` describes the output values without converting them.

Use `RegressionModule` and `RegressionDataModule` from this package for
[checkpoint restoration](../guides/release.md#release-a-pipeline).
Read the [result](ml.md#regression) from `output.estimates["height"]`.

::: geosave.ml.torch.tasks.regression.supervised
    options:
      show_root_heading: false
      show_submodules: false
      heading_level: 3

## classification/supervised

`ClassificationDataset` raises `NotImplementedError`. The built-in training loader is unavailable.

::: geosave.ml.torch.tasks.classification.supervised
    options:
      show_root_heading: false
      show_submodules: false
      heading_level: 3

## pretraining/mim

`MIMDataset` raises `NotImplementedError`. The built-in training loader is unavailable.

::: geosave.ml.torch.tasks.pretraining.mim
    options:
      show_root_heading: false
      show_submodules: false
      heading_level: 3
