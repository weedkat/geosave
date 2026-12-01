"""Mean Teacher regression: an EMA teacher's weak-view values supervise strong views."""

from .datamodule import DataModule, TrainingBatch
from .dataset import UnlabeledDataset
from .module import Module

__all__ = ["DataModule", "Module", "TrainingBatch", "UnlabeledDataset"]
