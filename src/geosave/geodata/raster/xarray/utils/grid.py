"""Read the grid that several rasters share."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import xarray as xr
from odc.geo.geobox import GeoBox

from geosave.typing import Raster


def common_geobox(rasters: Mapping[Any, Raster]) -> GeoBox:
    """Return the one grid that all rasters lie on.

    xarray combines rasters by their coordinate values alone. It adds rasters
    from two UTM zones without an error, and turns `(y, x)` and
    `(latitude, longitude)` rasters on one grid into a raster with four dimensions.

    Args:
        rasters: Rasters by the name to show in the error.

    Returns:
        The shared grid.

    Raises:
        xarray.AlignmentError: A raster has another grid or other names for
            its spatial dimensions.

    Examples:
        >>> grid = common_geobox({"optical": optical, "radar": radar})
    """
    (first_name, first), *others = rasters.items()
    grid = first.gs.geobox
    for name, raster in others:
        if raster.gs.geobox != grid or raster.gs.spatial_dims != first.gs.spatial_dims:
            raise xr.AlignmentError(
                f"Raster {name!r} is not on the grid of {first_name!r}. "
                "Match them first with .gs.reproject(other.gs.geobox)."
            )

    return grid
