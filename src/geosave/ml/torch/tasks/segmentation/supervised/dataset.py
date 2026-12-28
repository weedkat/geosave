"""Aligned input rasters and class IDs for segmentation."""

from collections.abc import Sequence

import torch
import xarray as xr
from dask.base import compute
from tensordict import TensorDict
from torch.utils.data import Dataset

import geosave as gs
from geosave.ml.pipeline.preprocessing.raster.base import RasterStep, preprocess_rasters
from geosave.ml.torch.tasks.sampling import crop_pair
from geosave.typing import NamedRasters


class SemSegDataset(Dataset):
    """Open paired segmentation inputs and targets lazily.

    Each row pairs one prepared image or series with a target on the same
    grid. Preprocessing determines the input dtypes and temporal dimensions.

    Args:
        raster_paths: Named input paths for each row.
        target_paths: Target files in the same row order.
        preprocessing: Steps applied to the input rasters.
        raster_keys: Prepared rasters to sample for the model.
        crop_size: Draw a random training square of this size in pixels.
            Omit to load the full row for evaluation.
        remap: Mapping from stored codes to class IDs. Omit for existing class IDs.
        nodata: Class ID ignored during training and evaluation.
    """

    def __init__(
        self,
        raster_paths: list[dict[str, str]],
        target_paths: list[str],
        *,
        preprocessing: Sequence[RasterStep],
        raster_keys: list[str],
        crop_size: int | None = None,
        remap: dict[int, int] | None = None,
        nodata: int = 255,
    ) -> None:
        self.preprocessing = preprocessing
        self.raster_keys = raster_keys
        self.crop_size = crop_size
        self.remap = remap
        self.nodata = nodata

        self.inputs: list[NamedRasters] = []
        self.targets: list[xr.DataArray] = []
        for paths, path in zip(raster_paths, target_paths, strict=True):
            target = self.open_target(path)
            if crop_size is not None and not 0 < crop_size <= min(target.shape):
                raise ValueError(
                    f"crop_size {crop_size} must fit inside {target.shape} for {path!r}"
                )
            self.inputs.append(self.open_inputs(paths))
            self.targets.append(target)

    def open_inputs(self, paths: dict[str, str]) -> NamedRasters:
        """Open and preprocess one row of named rasters lazily."""
        rasters = {name: gs.open_raster(path) for name, path in paths.items()}
        prepared = preprocess_rasters(rasters, self.preprocessing)
        return {name: prepared[name] for name in self.raster_keys}

    def open_target(self, path: str) -> xr.DataArray:
        """Open this row's class IDs using the training label mapping."""
        raster = gs.open_raster(path)
        bands = raster.gs.spatial_vars
        if len(bands) != 1:
            raise ValueError(f"target {path!r} must have one band, got {len(bands)}")

        flags = raster[bands[0]]
        if flags.ndim != 2:
            raise ValueError(
                f"target {path!r} must have only two spatial dimensions, got {flags.dims}"
            )
        if flags.dtype.kind not in "iu":
            raise ValueError(
                f"target {path!r} must contain integer codes, got {flags.dtype}"
            )

        target = flags.astype("int64")
        if self.remap is not None:
            target = target.gs.remap(self.remap)
            target.gs.nodata = self.nodata
        return target

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int) -> tuple[TensorDict, torch.Tensor]:
        """Load one row and crop its aligned tensors together for training."""
        inputs, target = compute(self.inputs[index], self.targets[index])
        images = {
            name: scene.to_dataarray("band").gs.to_tensor().float()
            for name, scene in inputs.items()
        }
        labels = target.gs.to_tensor()
        if self.crop_size is not None:
            return crop_pair(images, labels, self.crop_size)
        return TensorDict(images, batch_size=[]), labels.tensor
