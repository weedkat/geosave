"""Acquire missing raster observations for a region."""

from dataclasses import dataclass

import xarray as xr
from dask.base import compute

from geosave.geodata.products.base import RasterProduct
from geosave.geodata.region.region import GeoRegion
from geosave.typing import NamedRasters, URLPath


@dataclass(frozen=True)
class RasterIngestorOutput:
    """Acquired data and names of new datasets awaiting materialization."""

    rasters: NamedRasters
    pending: tuple[str, ...] = ()

    def materialize(self, staging_folder: URLPath | None = None) -> NamedRasters:
        """Load pending acquisitions once and preserve supplied rasters.

        Args:
            staging_folder: Write raw datasets to `rasters.zarr` in this folder
                and reopen them lazily. Omit to load them into memory.

        Returns:
            Named rasters with only the fetched datasets loaded or staged.

        Raises:
            FileExistsError: The requested staging store already exists.
            TypeError: A pending observation is not a Dataset.
        """
        if not self.pending:
            return self.rasters

        fetched = {}
        for name in self.pending:
            raster = self.rasters[name]
            if not isinstance(raster, xr.Dataset):
                raise TypeError(f"pending observation {name!r} must be a Dataset")
            fetched[name] = raster

        if staging_folder is None:
            (loaded,) = compute(fetched)
        else:
            from .staging import stage_rasters

            loaded = stage_rasters(fetched, staging_folder)

        return {**self.rasters, **loaded}


class RasterIngestor:
    """Resolve raw observations by name, leaving supplied rasters untouched.

    Args:
        products: Raster keys and the products that can supply them. Training
            files use the same keys. Configure transformations in preprocessing.
    """

    def __init__(self, products: dict[str, RasterProduct]) -> None:
        self.products = products

    def __call__(
        self, region: GeoRegion | None = None, *, rasters: NamedRasters | None = None
    ) -> RasterIngestorOutput:
        """Fetch missing products without reading pixels.

        Args:
            region: Area and dates to request. Omit when all products are supplied.
            rasters: Existing observations keyed by name. Each supplied key skips
                acquisition for that product.

        Returns:
            All observations and the names of newly acquired datasets.

        Raises:
            KeyError: A product is missing and no region was supplied.
            TypeError: A product returned a value other than a Dataset.
        """
        observations = dict(rasters) if rasters is not None else {}
        pending = []

        for name, product in self.products.items():
            if name in observations:
                continue

            if region is None:
                raise KeyError(f"missing raster {name!r} requires a region")
            scene = product.load(region)
            if not isinstance(scene, xr.Dataset):
                raise TypeError(f"product for {name!r} must return a Dataset")
            observations[name] = scene
            pending.append(name)

        return RasterIngestorOutput(rasters=observations, pending=tuple(pending))
