"""Summarise raster observations over vector polygons."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, cast

import geopandas as gpd
import pandas as pd
import xarray as xr
from odc.geo.crs import CRS

from geosave.geodata.conventions import BAND_DIMENSION, TIME_COORDINATE
from geosave.typing import Raster

# Area a density is stated per, as in "Mg ha-1".
type AreaUnit = Literal["m2", "ha", "km2"]

# Square metres in each area unit.
SQUARE_METRES: dict[AreaUnit, float] = {"m2": 1.0, "ha": 1e4, "km2": 1e6}


def zonal_stats(
    features: gpd.GeoDataFrame,
    raster: Raster,
    stats: Sequence[str],
    *,
    per_area: AreaUnit | None,
) -> pd.DataFrame:
    """Project polygons once and summarise each observation in source row order."""
    from exactextract import exact_extract

    if isinstance(raster, xr.Dataset):
        raster = raster[list(raster.gs.spatial_vars)]
    elif BAND_DIMENSION in raster.dims:
        raster = raster.gs.to_dataset()

    crs = raster.odc.crs
    polygons = features.to_crs(crs.wkt)

    if per_area is not None:
        stats = _area_weighted_stats(stats, crs)

    def summarize(observation: Raster) -> pd.DataFrame:
        table = cast(
            "pd.DataFrame",
            exact_extract(observation, polygons, stats, output="pandas"),
        )
        table.index = polygons.index

        # exactextract includes band names only for multiple bands.
        if isinstance(observation, xr.DataArray):
            if observation.name is not None:
                table = table.add_prefix(f"{observation.name}_")
        elif len(observation.data_vars) == 1:
            (band,) = observation.data_vars
            table = table.add_prefix(f"{band}_")

        if per_area is not None:
            totals = table.columns.str.rsplit("_", n=1).str[-1].isin(["sum", "count"])
            table.loc[:, totals] /= SQUARE_METRES[per_area]

        return table

    if TIME_COORDINATE not in raster.dims:
        return summarize(raster)

    times = raster.indexes[TIME_COORDINATE]
    tables = [summarize(raster.isel(time=i)) for i in range(len(times))]
    return pd.concat(tables, keys=times).swaplevel()


def _area_weighted_stats(stats: Sequence[str], crs: CRS) -> list[str]:
    """Ask exactextract to weight pixels by covered square metres."""
    if crs.geographic:
        weight = "coverage_weight=area_spherical_m2"
    elif crs.units == ("metre", "metre"):
        weight = "coverage_weight=area_cartesian"
    else:
        raise ValueError(f"per_area needs a grid in metres or degrees, got {crs.units}")

    if isinstance(stats, str):
        stats = [stats]

    operations = []
    for stat in stats:
        if stat.endswith(")"):
            operations.append(stat.removesuffix(")") + f",{weight})")
        else:
            operations.append(f"{stat}({weight})")

    return operations
