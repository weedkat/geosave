"""PyTorch: TensorDict models, task pipelines, and Lightning training.

Public names load on first use, so importing this package pays for neither
Transformers, Kornia nor Lightning. Each training method's classes are
imported from `geosave.ml.torch.tasks.<task>.<method>` and the model modules
from `geosave.ml.torch.models.modules`.
A workspace's `main.py` runs LightningCLI.

Examples:
    >>> from geosave.ml.torch import Module, SegmentationPipeline, list_modules
    >>> from geosave.ml.torch import ImageAugmenter, SegmentationMetrics
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .criterion.ohem import ProbOhemCrossEntropy2d
    from .metrics.base import TaskMetrics
    from .metrics.classification import ClassificationMetrics
    from .metrics.regression import RegressionMetrics
    from .metrics.segmentation import SegmentationMetrics
    from .models.catalog import (
        ModuleInfo,
        describe_module,
        list_encoder_weights,
        list_models,
        list_modules,
    )
    from .models.builder import ModelBuilder
    from .models.module import Module
    from .models.published import Published
    from .models.factory.classification import create_classification_model
    from .models.factory.detection import create_detection_model
    from .models.factory.regression import create_regression_model
    from .models.factory.segmentation import create_segmentation_model
    from .models.registry import Registry
    from .optim.param_groups import group_parameters
    from .pipelines.base import TorchPipeline
    from .pipelines.classification import (
        ClassificationInput,
        ClassificationOutput,
        ClassificationPipeline,
    )
    from .pipelines.regression import (
        RegressionInput,
        RegressionOutput,
        RegressionPipeline,
    )
    from .pipelines.segmentation import (
        SegmentationInput,
        SegmentationOutput,
        SegmentationPipeline,
    )
    from .transforms.augmenter import (
        DataKey,
        ImageAugmenter,
        create_augmentation_sequence,
    )
    from .transforms.mixing import CutMix, draw_cutmix_masks
    from .transforms.views import Views, augment_views

_LAZY = {
    # The model
    "Module": ".models.module",
    "ModelBuilder": ".models.builder",
    "Published": ".models.published",
    "Registry": ".models.registry",
    "ModuleInfo": ".models.catalog",
    "describe_module": ".models.catalog",
    "list_encoder_weights": ".models.catalog",
    "list_models": ".models.catalog",
    "list_modules": ".models.catalog",
    "create_segmentation_model": ".models.factory.segmentation",
    "create_regression_model": ".models.factory.regression",
    "create_classification_model": ".models.factory.classification",
    "create_detection_model": ".models.factory.detection",
    "ClassificationInput": ".pipelines.classification",
    "ClassificationOutput": ".pipelines.classification",
    "TorchPipeline": ".pipelines.base",
    "ClassificationPipeline": ".pipelines.classification",
    "RegressionInput": ".pipelines.regression",
    "RegressionOutput": ".pipelines.regression",
    "RegressionPipeline": ".pipelines.regression",
    "SegmentationInput": ".pipelines.segmentation",
    "SegmentationOutput": ".pipelines.segmentation",
    "SegmentationPipeline": ".pipelines.segmentation",
    # Training
    "ClassificationMetrics": ".metrics.classification",
    "CutMix": ".transforms.mixing",
    "DataKey": ".transforms.augmenter",
    "ImageAugmenter": ".transforms.augmenter",
    "ProbOhemCrossEntropy2d": ".criterion.ohem",
    "RegressionMetrics": ".metrics.regression",
    "SegmentationMetrics": ".metrics.segmentation",
    "TaskMetrics": ".metrics.base",
    "Views": ".transforms.views",
    "augment_views": ".transforms.views",
    "create_augmentation_sequence": ".transforms.augmenter",
    "draw_cutmix_masks": ".transforms.mixing",
    "group_parameters": ".optim.param_groups",
}

__all__ = [
    "ClassificationMetrics",
    "ClassificationInput",
    "ClassificationOutput",
    "ClassificationPipeline",
    "CutMix",
    "DataKey",
    "ImageAugmenter",
    "ModelBuilder",
    "Module",
    "ModuleInfo",
    "ProbOhemCrossEntropy2d",
    "Published",
    "Registry",
    "RegressionMetrics",
    "RegressionInput",
    "RegressionOutput",
    "RegressionPipeline",
    "SegmentationMetrics",
    "SegmentationInput",
    "SegmentationOutput",
    "SegmentationPipeline",
    "TaskMetrics",
    "TorchPipeline",
    "Views",
    "augment_views",
    "describe_module",
    "list_encoder_weights",
    "list_models",
    "create_augmentation_sequence",
    "create_classification_model",
    "create_detection_model",
    "create_regression_model",
    "create_segmentation_model",
    "draw_cutmix_masks",
    "group_parameters",
    "list_modules",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        return getattr(import_module(_LAZY[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
