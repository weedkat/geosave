"""Supervised pixelwise regression: physical values per pixel, such as biomass."""

from .datamodule import DataModule
from .dataset import InputSample, Sample, SampleDataset
from .module import Module

__all__ = ["DataModule", "InputSample", "Module", "Sample", "SampleDataset"]
