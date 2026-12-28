"""Unlabelled segmentation inputs for the weak and strong views in FixMatch."""

from collections.abc import Sequence
from typing import cast

from dask.base import compute
from tensordict import TensorDict
from torch.utils.data import Dataset

import geosave as gs
from geosave.geodata.raster.torch.geotensor import GeoTensor
from geosave.geodata.raster.torch.transforms.crop import random_crop
from geosave.ml.pipeline.preprocessing.raster.base import RasterStep, preprocess_rasters
from geosave.typing import NamedRasters


class UnlabeledDataset(Dataset):
    """Draw one random crop per unlabelled observation.

    Both views start from the same pixels and context. The DataModule
    augments them on the training device.

    Args:
        raster_paths: One mapping of raster names to files per row.
        preprocessing: Input preparation shared with the labelled dataset.
        chip_size: Side length of each crop in pixels.
        raster_keys: Prepared rasters to sample for the model.
    """

    def __init__(
        self,
        raster_paths: list[dict[str, str]],
        preprocessing: Sequence[RasterStep],
        *,
        chip_size: int,
        raster_keys: list[str],
    ) -> None:
        self.preprocessing = preprocessing
        self.chip_size = chip_size
        self.raster_keys = raster_keys
        self.inputs = [self.open_inputs(paths) for paths in raster_paths]
        if not self.inputs:
            raise ValueError("empty unlabelled table")

    def open_inputs(self, paths: dict[str, str]) -> NamedRasters:
        """Open and preprocess one unlabelled observation lazily."""
        rasters = {name: gs.open_raster(path) for name, path in paths.items()}
        prepared = preprocess_rasters(rasters, self.preprocessing)
        return {name: prepared[name] for name in self.raster_keys}

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int) -> dict[str, GeoTensor]:
        """Draw one crop shared by the weak and strong views."""
        (inputs,) = compute(self.inputs[index])
        images = {
            name: scene.to_dataarray("band").gs.to_tensor().float()
            for name, scene in inputs.items()
        }
        crop = random_crop(TensorDict(images, batch_size=[]), self.chip_size)
        return {name: cast(GeoTensor, crop[name]) for name in images}
