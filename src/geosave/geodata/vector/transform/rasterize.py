"""Place feature properties together on one spatial grid."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from odc.geo.geobox import GeoBox
from rasterio import features

from geosave.geodata.raster.utils.wrap import wrap_raster

if TYPE_CHECKING:
    from geosave.typing import Dataset


def rasterize(
    rows: gpd.GeoDataFrame, grid: GeoBox, *, nodata: int | float | None
) -> Dataset:
    """Burn one observation's properties onto a grid in the same CRS."""
    values = rows.drop(columns=rows.geometry.name)
    present = values.notna().any(axis=1)
    geometry = rows.geometry.loc[present]
    values = values.loc[present]

    # Burn row positions once so all properties come from the same feature.
    feature_ids = np.full(grid.shape, -1, dtype="int32")
    if not geometry.empty:
        features.rasterize(
            zip(geometry, range(len(geometry))),
            out=feature_ids,
            transform=grid.transform,
        )

    covered = feature_ids >= 0
    source_rows = feature_ids[covered]
    fill = np.nan if nodata is None else nodata

    variables = {}
    for name, column in values.items():
        data = _pixel_values(column, fill)
        pixels = np.full(grid.shape, fill, dtype=data.dtype)
        pixels[covered] = data[source_rows]
        variables[name] = wrap_raster(pixels, grid, nodata=fill)

    return cast("Dataset", xr.Dataset(variables))


def _pixel_values(column: pd.Series, fill: int | float) -> np.ndarray:
    """Encode flags as integers and promote integers when NaN marks missing pixels."""
    dtype = column.dropna().to_numpy().dtype
    if dtype.kind == "b":
        dtype = np.dtype("uint8")
    if dtype.kind in "iu" and np.isnan(fill):
        dtype = np.dtype("float64")
    return column.to_numpy(dtype=dtype, na_value=fill)
