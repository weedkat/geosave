"""Acquisition of georeferenced raster measurements."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

import xarray as xr
from odc.geo.geobox import GeoBox

from geosave.geodata.region.region import GeoRegion


@dataclass(kw_only=True)
class RasterProduct(ABC):
    """Supply observations using an SDK, a catalog or local files.

    Args:
        bands: Measurement names to acquire in order, including any quality
            bands needed later. A product can advertise its supported names
            in `available_bands` when known before a search.
    """

    bands: list[str]
    name: ClassVar[str]
    description: ClassVar[str]
    available_bands: ClassVar[tuple[str, ...] | None] = None

    def __post_init__(self) -> None:
        if not self.bands or len(set(self.bands)) != len(self.bands):
            raise ValueError("bands must contain one or more unique names")
        if self.available_bands is not None:
            for band in self.bands:
                if band not in self.available_bands:
                    raise ValueError(f"{band!r} is not a {self.name} band")

    @abstractmethod
    def load(self, region: GeoRegion, *, geobox: GeoBox | None = None) -> xr.Dataset:
        """Acquire the configured bands, keeping the stored measurement units.

        Args:
            region: Place and optional date range to acquire.
            geobox: Exact destination grid, overriding the product's grid defaults.

        Returns:
            One variable per band on a shared spatial grid, optionally dated.
            Preserve nodata, packing, class metadata and lazy reads where supported.
        """
