# Training tasks

For each task, import the data and training modules from the same method
package or use the corresponding `class_path` entries in the
[workspace config](../guides/train.md#the-config).

| Method | Inputs | Classes |
| --- | --- | --- |
| [Supervised segmentation](#segmentationsupervised) | Images paired with class ID rasters | [`SemSegDataModule`](#geosave.ml.torch.tasks.segmentation.supervised.SemSegDataModule) · [`SemSegModule`](#geosave.ml.torch.tasks.segmentation.supervised.SemSegModule) |
| [FixMatch](#segmentationfixmatch) | Labelled pairs and an unlabelled training table | [`SemSegDataModule`](#geosave.ml.torch.tasks.segmentation.fixmatch.SemSegDataModule) · [`SemSegModule`](#geosave.ml.torch.tasks.segmentation.fixmatch.SemSegModule) |
| [Supervised regression](#regressionsupervised) | Images paired with continuous measurements | [`RegressionDataModule`](#geosave.ml.torch.tasks.regression.supervised.RegressionDataModule) · [`RegressionModule`](#geosave.ml.torch.tasks.regression.supervised.RegressionModule) |
| [Supervised classification](#classificationsupervised) | One integer class ID per image or series | [`ClassificationDataModule`](#geosave.ml.torch.tasks.classification.supervised.ClassificationDataModule) · [`ClassificationModule`](#geosave.ml.torch.tasks.classification.supervised.ClassificationModule) |
| [Masked image modelling](#pretrainingmim) | Unlabelled imagery | [`MIMDataModule`](#geosave.ml.torch.tasks.pretraining.mim.MIMDataModule) · [`MIMModule`](#geosave.ml.torch.tasks.pretraining.mim.MIMModule) |

## segmentation/supervised

::: geosave.ml.torch.tasks.segmentation.supervised
    options:
      show_root_heading: false
      show_submodules: false
      heading_level: 3

## segmentation/fixmatch

Use [FixMatch](../guides/train.md#train-with-fixmatch) to train with both
labelled and unlabelled imagery.

::: geosave.ml.torch.tasks.segmentation.fixmatch
    options:
      show_root_heading: false
      show_submodules: false
      heading_level: 3

## regression/supervised

See [Train a regression model](../guides/train.md#train-a-regression-model)
for the target table and a complete workspace config.

Use the same `variables` list on both modules. Its order connects target
bands to model outputs. The [regression predictor](ml-torch.md#geosave.ml.torch.RegressionPredictor)
returns one named estimate per variable. For a target such as height,
set `variables=["height"]` and use `units=["m"]` on the DataModule when
the decoded measurements are already in metres.

::: geosave.ml.torch.tasks.regression.supervised
    options:
      show_root_heading: false
      show_submodules: false
      heading_level: 3

## regression/mean_teacher

These classes are placeholders and raise `NotImplementedError`.

::: geosave.ml.torch.tasks.regression.mean_teacher
    options:
      show_root_heading: false
      show_submodules: false
      heading_level: 3

## classification/supervised

See [Train an image classifier](../guides/train.md#train-an-image-classifier)
for a two-sensor table, workspace config and release. The
[classification predictor](ml-torch.md#geosave.ml.torch.ClassificationPredictor)
returns one GeoDataFrame row per temporal sample, with its footprint,
class ID, class name and confidence.

::: geosave.ml.torch.tasks.classification.supervised
    options:
      show_root_heading: false
      show_submodules: false
      heading_level: 3

## pretraining/mim

See [Pretrain an encoder](../guides/train.md#pretrain-an-encoder) for a
workspace config and an example of transferring the encoder to segmentation.
The DataModule creates targets from the prepared imagery. Only hidden
pixels contribute to the mean absolute error.

::: geosave.ml.torch.tasks.pretraining.mim
    options:
      show_root_heading: false
      show_submodules: false
      heading_level: 3
