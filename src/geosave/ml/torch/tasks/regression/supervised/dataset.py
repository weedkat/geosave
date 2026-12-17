"""Random training crops and systematic evaluation chips for regression."""

from collections.abc import Mapping

import xarray as xr
from dask.base import compute
from torch.utils.data import Dataset

import geosave as gs
from geosave.errors import RasterValidationError
from geosave.geodata.raster.context.readers import read_context
from geosave.geodata.raster.context.typing import ContextReader
from geosave.geodata.raster.sampling.chipper import RasterChipper
from geosave.geodata.raster.transform.extent import Padding
from geosave.geodata.raster.utils.rasters import get_shared_grid
from geosave.ml.pipeline.preprocessing.raster.base import RasterPreprocessor
from geosave.typing import NamedRasters


class RegressionDataset(Dataset):
    """Tile the prepared inputs and keep full targets for evaluation.

    Each row pairs one prepared image or series with a target on the same
    grid. Preprocessing determines the input dtypes and temporal dimensions.

    Args:
        raster_paths: Named input paths for each row.
        target_paths: Target files in the same row order.
        preprocessor: Steps applied to the input rasters.
        context_readers: Readers for context derived from the sampled grid and dates.
        chip_size: Side length of the square sample in pixels.
        chip_overlap: Shared pixels or fraction of the chip size on each axis.
        chip_padding: How to extend inputs beyond the source grid.
        variables: Measurement bands in model output order.
    """

    def __init__(
        self,
        raster_paths: list[dict[str, str]],
        target_paths: list[str],
        *,
        preprocessor: RasterPreprocessor,
        context_readers: Mapping[str, ContextReader[NamedRasters]],
        chip_size: int,
        chip_overlap: int | float = 0,
        chip_padding: Padding = "reflect",
        variables: list[str],
    ) -> None:
        self.preprocessor = preprocessor
        self.context_readers = context_readers
        self.variables = variables

        inputs = [self.open_inputs(paths) for paths in raster_paths]
        self.chipper = RasterChipper(
            inputs, size=chip_size, overlap=chip_overlap, mode=chip_padding
        )
        self.targets: list[xr.Dataset] = []
        for source, path in zip(self.chipper.sources, target_paths, strict=True):
            target = self.open_target(path)
            target.gs.validate()
            if target.gs.geobox != source.geobox:
                raise RasterValidationError(f"target {path!r} is on a different grid")
            self.targets.append(target)

    def open_inputs(self, paths: dict[str, str]) -> NamedRasters:
        """Open and preprocess one row of named rasters lazily."""
        rasters = {name: gs.open_raster(path) for name, path in paths.items()}
        return self.preprocessor(rasters)

    def open_target(self, path: str) -> xr.Dataset:
        """Open this row's target measurements in prediction order."""
        target = gs.open_raster(path, mask_and_scale=True)[self.variables]
        for name, band in target.data_vars.items():
            if band.ndim != 2 or band.gs.spatial_dims is None:
                raise ValueError(
                    f"target {path!r} needs a two-dimensional band for {name!r}"
                )

        return target.astype("float32")

    def __len__(self) -> int:
        return len(self.chipper)

    def __getitem__(self, index: int):
        """Return one input chip, its context and its index."""
        return self.__getitems__([index])[0]

    def __getitems__(self, indices: list[int]):
        """Load input chips together and leave full targets lazy until merging.

        Returns:
            A list of samples in the requested order before collation.

            ```text
            (pixels, context, index)
             pixels   tensors by input name, (band, y, x) or (time, band, y, x)
             context  tensors by context input name
             index    chip index for merging predictions
            ```
        """
        chips = compute(*[self.chipper[index] for index in indices])
        samples = []
        for index, chip in zip(indices, chips, strict=True):
            pixels = {name: raster.gs.to_tensor() for name, raster in chip.items()}
            context = read_context(chip, self.context_readers, output="tensor")
            samples.append((pixels, context, index))
        return samples


class RandomRegressionDataset(Dataset):
    """Draw a fresh in-bounds crop and matching labels per row access.

    Each row pairs one prepared image or series with a target on the same
    grid. Preprocessing determines the input dtypes and temporal dimensions.

    Args:
        raster_paths: Named input paths for each row.
        target_paths: Target files in the same row order.
        preprocessor: Steps applied to the input rasters.
        context_readers: Readers for context derived from the sampled grid and dates.
        chip_size: Side length of the square sample in pixels.
        variables: Measurement bands in model output order.
    """

    def __init__(
        self,
        raster_paths: list[dict[str, str]],
        target_paths: list[str],
        *,
        preprocessor: RasterPreprocessor,
        context_readers: Mapping[str, ContextReader[NamedRasters]],
        chip_size: int,
        variables: list[str],
    ) -> None:
        self.preprocessor = preprocessor
        self.context_readers = context_readers
        self.variables = variables

        self.chip_size = chip_size
        self.inputs: list[NamedRasters] = []
        self.targets: list[xr.Dataset] = []
        for paths, target_path in zip(raster_paths, target_paths, strict=True):
            inputs = self.open_inputs(paths)
            target = self.open_target(target_path)
            grid = get_shared_grid(inputs, validate=True)
            target.gs.validate()
            if grid != target.gs.geobox:
                raise RasterValidationError(
                    f"target {target_path!r} is on a different grid"
                )
            if not 0 < chip_size <= min(grid.shape):
                raise ValueError(
                    f"chip_size {chip_size} must fit inside {tuple(grid.shape)} for {target_path!r}"
                )

            self.inputs.append(inputs)
            self.targets.append(target)

    def open_inputs(self, paths: dict[str, str]) -> NamedRasters:
        """Open and preprocess one row of named rasters lazily."""
        rasters = {name: gs.open_raster(path) for name, path in paths.items()}
        return self.preprocessor(rasters)

    def open_target(self, path: str) -> xr.Dataset:
        """Open this row's target measurements in prediction order."""
        target = gs.open_raster(path, mask_and_scale=True)[self.variables]
        for name, band in target.data_vars.items():
            if band.ndim != 2 or band.gs.spatial_dims is None:
                raise ValueError(
                    f"target {path!r} needs a two-dimensional band for {name!r}"
                )

        return target.astype("float32")

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int):
        """Draw one window for all inputs and the corresponding target.

        Returns:
            ```text
            (pixels, context, target)
             pixels   tensors by input name, (band, y, x) or (time, band, y, x)
             context  tensors by context input name
             target   float32 measurements, (variable, y, x)
            ```
        """
        inputs = gs.random_crop(self.inputs[index], size=self.chip_size)
        target = self.targets[index].gs.crop_to_grid(get_shared_grid(inputs))
        inputs, target = compute(inputs, target)

        pixels = {name: raster.gs.to_tensor() for name, raster in inputs.items()}
        context = read_context(inputs, self.context_readers, output="tensor")
        return pixels, context, target.gs.to_tensor()
