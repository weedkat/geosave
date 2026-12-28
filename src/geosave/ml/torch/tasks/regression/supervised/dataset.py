"""Random training crops and systematic evaluation chips for regression."""

from collections.abc import Sequence

import xarray as xr
from dask.base import compute
from tensordict import TensorDict
from torch.utils.data import Dataset

import geosave as gs
from geosave.geodata.raster.xarray.transforms.chips import RasterChipper
from geosave.geodata.raster.xarray.utils.grid import common_geobox
from geosave.ml.pipeline.preprocessing.raster.base import RasterStep, preprocess_rasters
from geosave.ml.torch.tasks.sampling import crop_pair
from geosave.typing import NamedRasters, Padding


class RegressionDataset(Dataset):
    """Tile the prepared inputs and keep full targets for evaluation.

    Each row pairs one prepared image or series with a target on the same
    grid. Preprocessing determines the input dtypes and temporal dimensions.

    Args:
        raster_paths: Named input paths for each row.
        target_paths: Target files in the same row order.
        preprocessing: Steps applied to the input rasters.
        raster_keys: Prepared rasters to sample for the model.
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
        preprocessing: Sequence[RasterStep],
        raster_keys: list[str],
        chip_size: int,
        chip_overlap: int | float = 0,
        chip_padding: Padding = "reflect",
        variables: list[str],
    ) -> None:
        self.preprocessing = preprocessing
        self.raster_keys = raster_keys
        self.variables = variables

        inputs = [self.open_inputs(paths) for paths in raster_paths]
        self.chipper = RasterChipper(
            inputs, size=chip_size, overlap=chip_overlap, mode=chip_padding
        )
        self.targets: list[xr.Dataset] = []
        for rasters, path in zip(inputs, target_paths, strict=True):
            target = self.open_target(path)
            common_geobox({**rasters, path: target})
            self.targets.append(target)

    def open_inputs(self, paths: dict[str, str]) -> NamedRasters:
        """Open and preprocess one row of named rasters lazily."""
        rasters = {name: gs.open_raster(path) for name, path in paths.items()}
        prepared = preprocess_rasters(rasters, self.preprocessing)
        return {name: prepared[name] for name in self.raster_keys}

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
        """Return one GeoTensor per input and the chip index."""
        return self.__getitems__([index])[0]

    def __getitems__(self, indices: list[int]):
        """Load input chips together and leave full targets lazy until merging.

        Returns:
            A list of samples in the requested order before collation.

            ```text
            (images, index)
             images   GeoTensors by input name, (band, y, x) or (time, band, y, x)
             index    chip index for merging predictions
            ```
        """
        chips = compute(*[self.chipper[index] for index in indices])
        samples = []
        for index, chip in zip(indices, chips, strict=True):
            images = {
                name: scene.to_dataarray("band").gs.to_tensor().float()
                for name, scene in chip.items()
            }
            samples.append((TensorDict(images, batch_size=[]), index))
        return samples


class RandomRegressionDataset(Dataset):
    """Draw a fresh in-bounds crop and matching labels per row access.

    Each row pairs one prepared image or series with a target on the same
    grid. Preprocessing determines the input dtypes and temporal dimensions.

    Args:
        raster_paths: Named input paths for each row.
        target_paths: Target files in the same row order.
        preprocessing: Steps applied to the input rasters.
        raster_keys: Prepared rasters to sample for the model.
        chip_size: Side length of the square sample in pixels.
        variables: Measurement bands in model output order.
    """

    def __init__(
        self,
        raster_paths: list[dict[str, str]],
        target_paths: list[str],
        *,
        preprocessing: Sequence[RasterStep],
        raster_keys: list[str],
        chip_size: int,
        variables: list[str],
    ) -> None:
        self.preprocessing = preprocessing
        self.raster_keys = raster_keys
        self.variables = variables

        self.chip_size = chip_size
        self.inputs: list[NamedRasters] = []
        self.targets: list[xr.Dataset] = []
        for paths, target_path in zip(raster_paths, target_paths, strict=True):
            inputs = self.open_inputs(paths)
            target = self.open_target(target_path)
            grid = common_geobox({**inputs, target_path: target})
            if not 0 < chip_size <= min(grid.shape):
                raise ValueError(
                    f"chip_size {chip_size} must fit inside {tuple(grid.shape)} for {target_path!r}"
                )

            self.inputs.append(inputs)
            self.targets.append(target)

    def open_inputs(self, paths: dict[str, str]) -> NamedRasters:
        """Open and preprocess one row of named rasters lazily."""
        rasters = {name: gs.open_raster(path) for name, path in paths.items()}
        prepared = preprocess_rasters(rasters, self.preprocessing)
        return {name: prepared[name] for name in self.raster_keys}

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
            (images, target)
             images   GeoTensors by input name, (band, y, x) or (time, band, y, x)
             target   float32 measurements, (variable, y, x)
            ```
        """
        inputs, target = compute(self.inputs[index], self.targets[index])
        images = {
            name: scene.to_dataarray("band").gs.to_tensor().float()
            for name, scene in inputs.items()
        }
        # Joint computation can reuse the input Dataset in its original band order.
        target = target[self.variables].to_dataarray("band")
        return crop_pair(images, target.gs.to_tensor(), self.chip_size)
