# PyTorch models and pipelines

Import these interfaces from `geosave.ml.torch`. See [task outputs](ml.md#task-outputs) for result fields and publication.

| Task | Start here |
| --- | --- |
| Build a model | [`gs.create_torch_model`](geosave.md#geosave.create_torch_model) · [`list_models`](#geosave.ml.torch.list_models) · [`list_encoder_weights`](#geosave.ml.torch.list_encoder_weights) · [`Module.from_config`](#geosave.ml.torch.Module.from_config) · [model components](modules.md) |
| Build by task | [`create_segmentation_model`](#geosave.ml.torch.create_segmentation_model) · [`create_regression_model`](#geosave.ml.torch.create_regression_model) · [`create_classification_model`](#geosave.ml.torch.create_classification_model) · [`create_detection_model`](#geosave.ml.torch.create_detection_model) |
| Inspect modules | [`list_modules`](#geosave.ml.torch.list_modules) · [`describe_module`](#geosave.ml.torch.describe_module) · [`ModuleInfo`](#geosave.ml.torch.ModuleInfo) |
| Compose modules | [`ModelBuilder`](#geosave.ml.torch.ModelBuilder) · [`Published`](#geosave.ml.torch.Published) · [`Module`](#geosave.ml.torch.Module) · [TensorDict examples](../guides/models.md#compose-a-model) |
| Check the model inputs | `model.in_keys` and `model.required_in_keys` · [inspect a release](../guides/pipeline.md#inspect-the-inputs-and-reuse-the-model) |
| Configure a dense pipeline | [`SegmentationPipeline`](#geosave.ml.torch.SegmentationPipeline) or [`RegressionPipeline`](#geosave.ml.torch.RegressionPipeline) · [pipeline stages](ml.md) |
| Classify whole images | [`ClassificationPipeline`](#geosave.ml.torch.ClassificationPipeline) |
| Run a detector directly | [Detector example](../guides/models.md#run-a-detector) |
| Train with Lightning | [Training tasks](tasks.md) · [augmentation](#geosave.ml.torch.ImageAugmenter) · [optimizer parameter groups](#geosave.ml.torch.group_parameters) |

## Model outputs

| Factory task | Output | Interpretation |
| --- | --- | --- |
| `segmentation` | `logits` | One score per class and pixel |
| `regression` | `logits` | One continuous estimate per variable and pixel |
| `classification` | `logits` | One score per class and group |
| `detection` | Boxes, labels and scores | [Call the detector directly](../guides/models.md#run-a-detector) |

The composed segmentation and regression models share a dense head.
`num_classes` and `out_channels` set its width for the respective tasks.
A complete architecture can have fixed outputs, such as Granite's biomass
estimate. [Training support](tasks.md) depends on the method.

## Classes and calls

::: geosave.ml.torch
    options:
      show_root_heading: false
      show_submodules: false
      filters: ["!^_", "!^model_config$", "^__call__$"]
