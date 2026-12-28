"""Create a raster by placing values on a grid."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import TYPE_CHECKING, cast

import dask.array as da
import numpy as np
import odc.geo.xr
import pandas as pd
import xarray as xr

from geosave.geodata.conventions import BAND_DIMENSION

if TYPE_CHECKING:
    import torch
    from odc.geo.gcp import GCPGeoBox
    from odc.geo.geobox import GeoBox

    from geosave.typing import DataArray

type TimeLabel = str | datetime | np.datetime64


def wrap_raster(
    values: np.ndarray | da.Array | torch.Tensor,
    grid: GeoBox | GCPGeoBox,
    *,
    name: str | None = None,
    time: TimeLabel
    | Sequence[TimeLabel]
    | pd.DatetimeIndex
    | xr.DataArray
    | None = None,
    crs_coord_name: str | None = "spatial_ref",
    always_yx: bool = False,
    dims: tuple[str, ...] | None = None,
    axis: int | None = None,
) -> DataArray:
    """Wrap values whose last two axes are a grid as a georeferenced DataArray.

    Wrap model output in the same `(y, x)` order as its grid, as
    `odc.geo.xr.wrap_xr` does. A 3-D array is `(band, y, x)`, or `(time, y, x)`
    with `time`. Name any other layout with `dims` and `axis`. ODC names the
    spatial dimensions after the CRS: `latitude`, `longitude` in degrees, `y`,
    `x` otherwise. Dask arrays stay lazy.

    Args:
        values: NumPy or Dask array, or a CPU tensor.
        grid: Grid the spatial axes lie on, such as `raster.gs.geobox`.
        name: Name of the DataArray.
        time: One label, or one per leading axis position, of a `time`
            dimension; a `(y, x)` array gains it with length one.
        crs_coord_name: Name of the CRS coordinate, as for odc's `wrap_xr`.
        always_yx: Name the spatial dimensions `y`, `x` whatever the CRS.
        dims: Names of every dimension, as for odc's `wrap_xr`.
        axis: Position of the y axis, as for odc's `wrap_xr`.

    Returns:
        DataArray on `grid`.

    Examples:
        >>> predicted = gs.wrap_raster(
        ...     class_ids, image.gs.geobox, name="class_id"
        ... ).gs.write_legend({0: "water", 1: "trees"})
        >>> predicted.gs.nodata = 255
        >>> predicted.dims
        ('y', 'x')
    """
    if not isinstance(values, np.ndarray | da.Array):
        values = np.asarray(values)

    # odc reads a scalar time only as str or datetime; a 1-D index covers every label.
    if time is not None:
        time = pd.DatetimeIndex(np.atleast_1d(np.asarray(time)))

    # odc expects (y, x, band) and calls a leading axis `time`. PyTorch puts bands first.
    bands_first = values.ndim == 3 and time is None and dims is None and axis is None
    raster = odc.geo.xr.wrap_xr(
        values,
        grid,
        time=time,
        crs_coord_name=crs_coord_name,
        always_yx=always_yx,
        dims=dims,
        axis=1 if bands_first else axis,
    )
    if bands_first:
        raster = raster.rename(time=BAND_DIMENSION)

    return cast("DataArray", raster.rename(name))
