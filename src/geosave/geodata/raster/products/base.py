"""Structural contract for raster acquisition."""

from typing import Protocol, runtime_checkable

import xarray as xr

from geosave.geodata.region.region import GeoRegion


@runtime_checkable
class RasterProduct(Protocol):
    """An SDK, catalog or local reader that can supply a raster for a region."""

    def load(self, region: GeoRegion) -> xr.Dataset:
        """Acquire measurements on a shared grid, preserving storage metadata.

        Args:
            region: Spatial extent and optional date range.

        Returns:
            A georeferenced Dataset with one variable per measurement.
        """
        ...
