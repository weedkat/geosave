"""Unlabelled segmentation inputs for the weak and strong views in FixMatch."""

from collections.abc import Mapping

from dask.base import compute
from torch.utils.data import Dataset

import geosave as gs
from geosave.geodata.raster.context.readers import read_context
from geosave.geodata.raster.context.typing import ContextReader
from geosave.ml.pipeline.preprocessing.raster.base import RasterPreprocessor
from geosave.typing import NamedRasters


class UnlabeledDataset(Dataset):
    """Draw one random crop per unlabelled observation.

    Both views start from the same pixels and context. The DataModule
    augments them on the training device.

    Args:
        raster_paths: One mapping of raster names to files per row.
        preprocessor: Input preparation shared with the labelled dataset.
        chip_size: Side length of each crop in pixels.
        context_readers: Readers for context such as location or date.
    """

    def __init__(
        self,
        raster_paths: list[dict[str, str]],
        preprocessor: RasterPreprocessor,
        *,
        chip_size: int,
        context_readers: Mapping[str, ContextReader[NamedRasters]],
    ) -> None:
        self.preprocessor = preprocessor
        self.chip_size = chip_size
        self.context_readers = context_readers
        self.inputs = [self.open_inputs(paths) for paths in raster_paths]
        if not self.inputs:
            raise ValueError("empty unlabelled table")

    def open_inputs(self, paths: dict[str, str]) -> NamedRasters:
        """Open and preprocess one unlabelled observation lazily."""
        rasters = {name: gs.open_raster(path) for name, path in paths.items()}
        return self.preprocessor(rasters)

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int):
        """Draw one crop shared by the weak and strong views.

        Returns:
            ```text
            (pixels, context)
             pixels   tensors by input name, (band, y, x) or (time, band, y, x)
             context  tensors by context input name
            ```
        """
        (chip,) = compute(gs.random_crop(self.inputs[index], size=self.chip_size))
        pixels = {name: raster.gs.to_tensor() for name, raster in chip.items()}
        context = read_context(chip, self.context_readers, output="tensor")
        return pixels, context
