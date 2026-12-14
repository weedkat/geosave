"""Train segmentation on labelled rasters and aligned views of unlabelled imagery."""

from .datamodule import SemSegDataModule
from .module import SemSegModule

__all__ = ["SemSegDataModule", "SemSegModule"]
