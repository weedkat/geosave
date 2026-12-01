"""PyTorch: the model chain and its modules, the predictors that run it, and Lightning training.

Public names load on first use, so importing this package pays for neither
Transformers, Kornia nor Lightning. Each training method's classes are
imported from `geosave.ml.torch.tasks.<task>.<method>`, the CLI from
`geosave.ml.torch.cli`, and the modules from `geosave.ml.torch.model.modules`.

Examples:
    >>> from geosave.ml.torch import ModelChain, SegmentationPredictor, list_models
    >>> from geosave.ml.torch import ImageAugmenter, SegmentationMetrics
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from geosave.ml.pipeline.prediction.torch.dense import DensePredictor
    from geosave.ml.pipeline.prediction.torch.regression import RegressionPredictor
    from geosave.ml.pipeline.prediction.torch.segmentation import SegmentationPredictor

    from .callbacks.segmentation import DensePredictionLogger
    from .criterion.ohem import ProbOhemCrossEntropy2d
    from .metrics.base import TaskMetrics
    from .metrics.classification import ClassificationMetrics
    from .metrics.regression import RegressionMetrics
    from .metrics.segmentation import SegmentationMetrics
    from .model.chain.catalog import list_models
    from .model.chain.chain import ModelChain
    from .model.chain.config import ModuleConfig
    from .model.chain.published import Published
    from .model.chain.registry import MODULES, Registry
    from .model.chain.spec import ModuleSpec
    from .optim.configure import configure_optimizers
    from .transforms.augmenter import DataKey, ImageAugmenter
    from .transforms.mixing import CutMix, cutmix_boxes
    from .transforms.views import Views, augment_views

_LAZY = {
    # The model
    "MODULES": ".model.chain.registry",
    "ModelChain": ".model.chain.chain",
    "ModuleConfig": ".model.chain.config",
    "ModuleSpec": ".model.chain.spec",
    "Published": ".model.chain.published",
    "Registry": ".model.chain.registry",
    "list_models": ".model.chain.catalog",
    # Predictors that run a model chain in a pipeline
    "DensePredictor": "geosave.ml.pipeline.prediction.torch.dense",
    "RegressionPredictor": "geosave.ml.pipeline.prediction.torch.regression",
    "SegmentationPredictor": "geosave.ml.pipeline.prediction.torch.segmentation",
    # Training
    "ClassificationMetrics": ".metrics.classification",
    "CutMix": ".transforms.mixing",
    "DataKey": ".transforms.augmenter",
    "DensePredictionLogger": ".callbacks.segmentation",
    "ImageAugmenter": ".transforms.augmenter",
    "ProbOhemCrossEntropy2d": ".criterion.ohem",
    "RegressionMetrics": ".metrics.regression",
    "SegmentationMetrics": ".metrics.segmentation",
    "TaskMetrics": ".metrics.base",
    "Views": ".transforms.views",
    "augment_views": ".transforms.views",
    "configure_optimizers": ".optim.configure",
    "cutmix_boxes": ".transforms.mixing",
}

__all__ = [
    "MODULES",
    "ClassificationMetrics",
    "CutMix",
    "DataKey",
    "DensePredictionLogger",
    "DensePredictor",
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
    "configure_optimizers",
    "cutmix_boxes",
    "list_models",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        return getattr(import_module(_LAZY[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
