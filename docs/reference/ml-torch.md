# geosave.ml.torch

| Task | Start here |
| --- | --- |
| Build a model | [`list_modules`](#geosave.ml.torch.list_modules) and [`ModelChain.from_config`](#geosave.ml.torch.ModelChain.from_config) · [model components](modules.md) |
| Check the model inputs | [`pixel_inputs`](#geosave.ml.torch.ModelChain.pixel_inputs) and [`context_inputs`](#geosave.ml.torch.ModelChain.context_inputs) · [inspect a release](../guides/pipeline.md#inspect-the-inputs-and-reuse-the-model) |
| Configure a dense predictor | [`SegmentationPredictor`](#geosave.ml.torch.SegmentationPredictor) or [`RegressionPredictor`](#geosave.ml.torch.RegressionPredictor) · [pipeline stages](ml.md) |
| Classify whole images | [`ClassificationPredictor`](#geosave.ml.torch.ClassificationPredictor) · [training and release](../guides/train.md#train-an-image-classifier) |
| Locate objects | [`DetectionPredictor`](#geosave.ml.torch.DetectionPredictor) · [detector example](../guides/models.md#use-a-detector-in-a-model-chain) |
| Train with Lightning | [Training tasks](tasks.md) · [augmentation](#geosave.ml.torch.ImageAugmenter) · [optimizer parameter groups](#geosave.ml.torch.group_parameters) |

::: geosave.ml.torch
    options:
      show_root_heading: false
      show_submodules: false
      filters: ["!^_", "!^model_config$", "^__call__$"]
