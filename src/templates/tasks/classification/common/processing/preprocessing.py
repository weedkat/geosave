"""Model input preparation shared by the Dataset and prediction pipeline."""

import xarray as xr

import geosave  # noqa: F401 - register the raster accessors
from geosave.ml import LeafStep


class Reflectance(LeafStep):
    """Select Sentinel-2 bands in model order and decode stored reflectance lazily.

    Args:
        nodes: Names of the leaves to prepare; None prepares every leaf.
    """

    def apply(self, raster: xr.Dataset) -> xr.Dataset:
        """Return B02, B03, B04 and B08 as decoded reflectance on the raster's grid."""
        selected = raster[["B02", "B03", "B04", "B08"]]
        for variable in selected.data_vars.values():
            if variable.dims != ("y", "x"):
                raise ValueError("Select one observation with the expected dimensions")
        return selected.gs.mask_and_scale()
