"""Supervised classification with one class ID per whole spatial sample."""

from .datamodule import ClassificationDataModule
from .dataset import ClassificationDataset
from .module import ClassificationModule, EncoderConfig

__all__ = [
    "ClassificationDataModule",
    "ClassificationDataset",
    "ClassificationModule",
    "EncoderConfig",
]
