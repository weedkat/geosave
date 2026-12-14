"""Acquire missing raster observations for a region."""

from dataclasses import replace

import xarray as xr

from geosave.geodata.products.base import RasterProduct
from geosave.ml.pipeline.typing import PipelineData
from geosave.typing import Raster


class Ingestor:
    """Resolve raw observations by name, leaving supplied rasters untouched.

    Args:
        products: Raster keys and the products that can supply them. Training
            files use the same keys. Configure transformations in preprocessing.
    """

    def __init__(self, products: dict[str, RasterProduct]) -> None:
        self.products = products

    def __call__(self, data: PipelineData) -> PipelineData:
        """Fetch only the missing Datasets for the region in the run metadata."""
        rasters: dict[str, Raster] = dict(data.rasters)
        for name, product in self.products.items():
            if name in rasters:
                continue

            scene = product.load(data.metadata["region"])
            if not isinstance(scene, xr.Dataset):
                raise TypeError(f"product for {name!r} must return a Dataset")
            rasters[name] = scene
        return replace(data, rasters=rasters)
