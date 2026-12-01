"""Contract for a builder of one raster from an external system."""

from abc import ABC, abstractmethod

import xarray as xr

from geosave.geodata.core.region import GeoRegion


class RasterIngestor(ABC):
    """A builder of one collection's raster over a region, from an external system.

    An ingestor returns one lazy Dataset with every band it loads, such as
    Sentinel-2 reflectance with its SCL. The pipeline places that Dataset in
    its raster tree as the leaf `name`, beside the other ingestors' leaves, and
    stages the tree when it is too large for memory.

    Attributes:
        name: Name of the collection's leaf in the raster tree.
    """

    name: str

    @abstractmethod
    def __call__(self, region: GeoRegion) -> xr.Dataset:
        """Build the collection's raster over a region.

        Args:
            region: Place and time span to read.

        Returns:
            One lazy Dataset `(time, y, x)`, one variable per band.
        """
