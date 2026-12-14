"""One raster or a mapping of named rasters, accepted alike by sampling."""

from collections.abc import Iterable, Mapping
from typing import TypeGuard, cast

import xarray as xr
from odc.geo.geobox import GeoBox

from geosave.errors import RasterValidationError
from geosave.geodata.conventions import END_DATETIME, START_DATETIME, TIME_COORDINATE
from geosave.typing import NamedRasters, Raster, RasterLike


def is_named(value: object) -> TypeGuard[NamedRasters]:
    """Tell a mapping of named rasters from a DataArray, Dataset or DataTree, which are mappings too."""
    return isinstance(value, Mapping) and not isinstance(value, Raster | xr.DataTree)


def as_rasters[T: RasterLike](
    value: T | Iterable[T],
) -> Iterable[T]:
    """Treat one raster or one mapping of named rasters as a sequence of one."""
    if isinstance(value, Raster | xr.DataTree) or is_named(value):
        return (cast("T", value),)
    return cast("Iterable[T]", value)


def time_coordinates(raster: Raster) -> xr.Dataset:
    """Collect dates and cell bounds, including scalar acquisition dates."""
    coords = {}
    for name in (TIME_COORDINATE, START_DATETIME, END_DATETIME):
        if name in raster.coords:
            coords[name] = raster.coords[name].variable
    return xr.Dataset(coords=coords)


def get_shared_grid(rasters: RasterLike) -> GeoBox:
    """Return the shared raster grid. Raise on empty or unequal grids."""
    if isinstance(rasters, Raster | xr.DataTree):
        grid = rasters.gs.geobox
    else:
        if not rasters:
            raise RasterValidationError("the mapping of named rasters is empty")

        grid = next(iter(rasters.values())).gs.geobox
        for name, raster in rasters.items():
            if raster.gs.geobox != grid:
                raise RasterValidationError(f"raster {name!r} is on a different grid")

    if grid is None:
        raise RasterValidationError("a raster requires a grid")

    return grid
