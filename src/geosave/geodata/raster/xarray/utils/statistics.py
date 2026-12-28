"""Summarize measurements and class labels across raster tiles."""

from __future__ import annotations

from collections.abc import Iterable

import dask.array as da
import numpy as np
import pandas as pd
import xarray as xr
from dask.base import compute

from geosave.typing import Raster


def raster_stats(rasters: Raster | Iterable[Raster]) -> pd.DataFrame:
    """Pool values by spatial band name across rasters of any size.

    Args:
        rasters: One array, one Dataset or an iterable with matching variable
            names. A DataArray contributes one row across all its dimensions.
            Decode packed values first to summarize physical measurements.

    Returns:
        Minimum, maximum, mean, population standard deviation and valid
        percentage in the first raster's variable order. NaN and each
        band's fill value are excluded.

    Raises:
        ValueError: Variable names differ or a variable has no valid values.

    Examples:
        >>> gs.raster_stats([tile_a, tile_b])
    """
    if isinstance(rasters, (xr.Dataset, xr.DataArray)):
        rasters = [rasters]

    tiles = [
        {raster.name: raster}
        if isinstance(raster, xr.DataArray)
        else dict(raster.data_vars)
        for raster in rasters
    ]
    names = list(tiles[0]) if tiles else []
    for tile in tiles[1:]:
        if set(tile) != set(names):
            raise ValueError(f"Expected variables {names}, got {list(tile)}")

    rows = []
    for name in names:
        blocks = []
        for tile in tiles:
            band = tile[name]
            fill = band.gs.nodata
            if fill is not None:
                band = band.where(band != fill)
            blocks.append(da.asarray(band.data, dtype="float64").ravel())

        values = da.concatenate(blocks)
        rows.append(
            [
                da.nanmin(values),
                da.nanmax(values),
                da.nanmean(values),
                da.nanstd(values),
                100.0 * (~da.isnan(values)).mean(),
            ]
        )

    # Schedule all reductions together so bands sharing a source read it once.
    (summaries,) = compute(rows)
    table = pd.DataFrame(
        summaries,
        index=pd.Index(names),
        columns=pd.Index(["minimum", "maximum", "mean", "stddev", "valid_percent"]),
    )
    empty = table.index[table["valid_percent"] == 0]
    if len(empty):
        raise ValueError(f"{empty[0]} has no valid values to summarize")
    return table


def class_percent(bands: xr.DataArray | Iterable[xr.DataArray]) -> pd.Series:
    """Pool class counts across labelled tiles, excluding nodata.

    Args:
        bands: One categorical band or an iterable sharing a CF class legend.

    Returns:
        Percentage by class name in legend order, including absent classes.

    Raises:
        ValueError: No bands were supplied or the bands lack a common legend.

    Examples:
        >>> gs.class_percent([tile_a.label, tile_b.label])
    """
    bands = [bands] if isinstance(bands, xr.DataArray) else list(bands)
    if not bands:
        raise ValueError("class_percent needs at least one band")

    class_map = bands[0].gs.class_map
    if class_map is None:
        raise ValueError("Define the band's classes with band.gs.class_map first")

    counts: dict[str, np.integer | da.Array] = {}
    for band in bands:
        if band.gs.class_map != class_map:
            raise ValueError(f"Expected all bands to share the class map {class_map}")

        fill = band.gs.nodata
        values = band.data
        for class_id, name in class_map.items():
            if class_id != fill:
                counts[name] = counts.get(name, 0) + (values == class_id).sum()

    (totals,) = compute(counts)
    frequencies = pd.Series(totals, name="percent", dtype="float64")
    return 100.0 * frequencies / frequencies.sum()
