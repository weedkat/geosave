"""One raster or a mapping of named rasters, for temporal grouping and chipping."""

from collections.abc import Iterable, Mapping
from typing import cast

import xarray as xr
from odc.geo.geobox import GeoBox

from geosave.errors import RasterValidationError
from geosave.geodata.conventions import END_DATETIME, START_DATETIME, TIME_COORDINATE
from geosave.typing import Raster, RasterLike


def as_rasters[T: RasterLike](
    value: T | Iterable[T],
) -> Iterable[T]:
    """Treat one raster or one mapping of named rasters as a sequence of one."""
    if isinstance(value, xr.DataArray | Mapping):
        return (cast("T", value),)
    return cast("Iterable[T]", value)


def time_coordinates(raster: Raster) -> xr.Dataset:
    """Collect dates and cell bounds, including scalar acquisition dates."""
    coords = {}
    for name in (TIME_COORDINATE, START_DATETIME, END_DATETIME):
        if name in raster.coords:
            coords[name] = raster.coords[name].variable
    return xr.Dataset(coords=coords)


def get_shared_grid(rasters: RasterLike, *, validate: bool = False) -> GeoBox:
    """Require one grid, optionally checking pixel centres as well."""
    if isinstance(rasters, Raster | xr.DataTree):
        if validate:
            rasters.gs.validate()
        grid = rasters.gs.geobox
    else:
        if not rasters:
            raise RasterValidationError("the mapping of named rasters is empty")

        grid = next(iter(rasters.values())).gs.geobox
        for name, raster in rasters.items():
            if validate:
                raster.gs.validate()
            if raster.gs.geobox != grid:
                raise RasterValidationError(f"raster {name!r} is on a different grid")

    if grid is None:
        raise RasterValidationError("a raster requires a grid")

    return grid
