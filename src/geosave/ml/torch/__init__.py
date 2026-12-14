"""PyTorch: the model chain and its modules, the predictors that run it, and Lightning training.

Public names load on first use, so importing this package pays for neither
Transformers, Kornia nor Lightning. Each training method's classes are
imported from `geosave.ml.torch.tasks.<task>.<method>` and the model modules
from `geosave.ml.torch.model.modules`. A workspace's `main.py` runs LightningCLI.

Examples:
    >>> from geosave.ml.torch import ModelChain, SegmentationPredictor, list_modules
    >>> from geosave.ml.torch import ImageAugmenter, SegmentationMetrics
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from geosave.ml.pipeline.prediction.torch.classification import (
        ClassificationPredictor,
    )
    from geosave.ml.pipeline.prediction.torch.dense import DensePredictor
    from geosave.ml.pipeline.prediction.torch.detection import DetectionPredictor
    from geosave.ml.pipeline.prediction.torch.regression import RegressionPredictor
    from geosave.ml.pipeline.prediction.torch.segmentation import (
        SegmentationPredictor,
    )

    from .criterion.ohem import ProbOhemCrossEntropy2d
    from .metrics.base import TaskMetrics
    from .metrics.classification import ClassificationMetrics
    from .metrics.regression import RegressionMetrics
    from .metrics.segmentation import SegmentationMetrics
    from .model.chain.catalog import list_modules
    from .model.chain.chain import ModelChain
    from .model.chain.config import ModuleConfig
    from .model.chain.published import Published
    from .model.chain.registry import MODULES, Registry
    from .model.chain.spec import ModuleSpec
    from .optim.param_groups import group_parameters
    from .transforms.augmenter import DataKey, ImageAugmenter
    from .transforms.mixing import CutMix, draw_cutmix_masks
    from .transforms.views import Views, augment_views

_LAZY = {
    # The model
    "MODULES": ".model.chain.registry",
    "ModelChain": ".model.chain.chain",
    "ModuleConfig": ".model.chain.config",
    "ModuleSpec": ".model.chain.spec",
    "Published": ".model.chain.published",
    "Registry": ".model.chain.registry",
    "list_modules": ".model.chain.catalog",
    # Predictors that run a model chain in a pipeline
    "ClassificationPredictor": "geosave.ml.pipeline.prediction.torch.classification",
    "DensePredictor": "geosave.ml.pipeline.prediction.torch.dense",
    "DetectionPredictor": "geosave.ml.pipeline.prediction.torch.detection",
    "RegressionPredictor": "geosave.ml.pipeline.prediction.torch.regression",
    "SegmentationPredictor": "geosave.ml.pipeline.prediction.torch.segmentation",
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
    "draw_cutmix_masks": ".transforms.mixing",
    "group_parameters": ".optim.param_groups",
}

__all__ = [
    "MODULES",
    "ClassificationMetrics",
    "ClassificationPredictor",
    "CutMix",
    "DataKey",
    "DensePredictor",
    "DetectionPredictor",
    "ImageAugmenter",
    "ModelChain",
    "ModuleConfig",
    "ModuleSpec",
    "ProbOhemCrossEntropy2d",
    "Published",
    "Registry",
    "RegressionMetrics",
    "RegressionPredictor",
    "SegmentationMetrics",
    "SegmentationPredictor",
    "TaskMetrics",
    "Views",
    "augment_views",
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
