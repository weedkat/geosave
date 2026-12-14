"""Grid requirements shared by native DataArrays and Datasets: a grid, and a place on Earth."""

from __future__ import annotations

import numpy as np
import xarray as xr

from geosave.errors import RasterValidationError


def gridded(raster: xr.DataArray | xr.Dataset) -> None:
    """Require a grid that places the raster's pixel centers, even without a CRS.

    Raises:
        RasterValidationError: ODC finds no grid or the coordinates disagree
            with the inferred affine transform.
    """
    grid = raster.gs.geobox
    if grid is None:
        raise RasterValidationError(
            "ODC finds no grid. Name the spatial dimensions as ODC does, "
            "y/x or latitude/longitude, with their coordinates."
        )

    # ODC infers spacing from the first two centers. A selection can leave
    # gaps farther along either axis. Allow roundoff in pixel units.
    axes = tuple(grid.coordinates.values()) if grid.axis_aligned else None
    for index, dim in enumerate(raster.gs.spatial_dims):
        coord = raster.coords.get(dim)
        if coord is None or coord.ndim != 1:
            continue

        values = coord.values
        if axes is None:
            # On a rotated grid these are positions on the source pixel lattice.
            if len(values) < 2:
                continue
            step = values[1] - values[0]
            centers = values[0] + step * np.arange(len(values))
        else:
            step = axes[index].resolution
            centers = axes[index].values

        if not step or not np.allclose(values, centers, rtol=0, atol=abs(step) * 1e-6):
            raise RasterValidationError(
                f"Coordinate {dim!r} does not follow the regular grid. "
                "Keep masked rows and columns or resample onto a regular grid."
            )


def georeferenced(raster: xr.DataArray | xr.Dataset) -> None:
    """Require a CRS on the grid already checked by `validate`.

    Raises:
        RasterValidationError: The grid has no CRS.
    """
    if raster.gs.crs is None:
        raise RasterValidationError(
            "The coordinate reference system (CRS) is missing. Declare the "
            "CRS of the existing coordinates with raster.odc.assign_crs(crs)."
        )
