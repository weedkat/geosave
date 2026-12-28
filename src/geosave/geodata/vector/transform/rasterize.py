"""Place feature properties together on one spatial grid."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from odc.geo.geobox import GeoBox
from rasterio import features

from geosave.geodata.raster.xarray.dataarray import wrap_raster

if TYPE_CHECKING:
    from geosave.typing import Dataset


def rasterize(
    rows: gpd.GeoDataFrame, grid: GeoBox, *, nodata: int | float | None
) -> Dataset:
    """Burn one observation's properties onto a grid in the same CRS."""
    attributes = rows.drop(columns=rows.geometry.name)
    has_attributes = attributes.notna().any(axis=1)
    geometries = rows.geometry.loc[has_attributes]
    attributes = attributes.loc[has_attributes]

    # Burn row positions once so all properties come from the same feature.
    row_indices = np.full(grid.shape, -1, dtype="int32")
    if not geometries.empty:
        features.rasterize(
            zip(geometries, range(len(geometries))),
            out=row_indices,
            transform=grid.transform,
        )

    covered = row_indices >= 0
    covered_row_indices = row_indices[covered]
    fill = np.nan if nodata is None else nodata

    variables = {}
    for name, column in attributes.items():
        column_values = _column_values(column, fill)
        raster_values = np.full(grid.shape, fill, dtype=column_values.dtype)
        raster_values[covered] = column_values[covered_row_indices]

        band = wrap_raster(raster_values, grid)
        band.gs.nodata = fill
        variables[name] = band

    return cast("Dataset", xr.Dataset(variables))


def _column_values(column: pd.Series, fill: int | float) -> np.ndarray:
    """Encode flags as integers and promote integers when NaN marks missing pixels."""
    dtype = column.dropna().to_numpy().dtype
    if dtype.kind == "b":
        dtype = np.dtype("uint8")
    if dtype.kind in "iu" and np.isnan(fill):
        dtype = np.dtype("float64")
    return column.to_numpy(dtype=dtype, na_value=fill)
