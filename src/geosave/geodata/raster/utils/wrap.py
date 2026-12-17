"""Place an array of pixels on a grid as a GeoSave raster."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any, cast

import dask.array as da
import numpy as np
import pandas as pd
import xarray as xr
from odc.geo.xr import wrap_xr as wrap_odc_xr

from geosave.geodata.conventions import BAND_DIMENSION
from geosave.typing import DataArray

if TYPE_CHECKING:
    import torch
    from odc.geo.gcp import GCPGeoBox
    from odc.geo.geobox import GeoBox

    from geosave.geodata.raster.utils.palette import ColorMap

type TimeLabel = str | datetime | np.datetime64


def wrap_raster(
    pixels: np.ndarray | da.Array | torch.Tensor,
    grid: GeoBox | GCPGeoBox,
    *,
    name: str | None = None,
    time: TimeLabel
    | Sequence[TimeLabel]
    | pd.DatetimeIndex
    | xr.DataArray
    | None = None,
    nodata: float | int | None = None,
    class_map: Mapping[int, str] | None = None,
    color_map: ColorMap | None = None,
    crs_coord_name: str | None = "spatial_ref",
    always_yx: bool = False,
    dims: tuple[str, ...] | None = None,
    axis: int | None = None,
    **attrs: Any,
) -> DataArray:
    """Wrap pixels whose last two axes are a grid as a georeferenced DataArray.

    `odc.geo.xr.wrap_xr` with GeoSave metadata: the inverse of `.gs.to_numpy()`
    and `.gs.to_tensor()` for a model's output. Without `time`, `dims` or
    `axis`, a `(band, y, x)` array stacks its bands on `band`. Dask arrays
    stay lazy.

    Args:
        pixels: NumPy or dask array, or a CPU tensor.
        grid: Grid the spatial axes lie on, such as `raster.gs.geobox`.
        name: Name of the DataArray.
        time: One label, or one per leading axis position, of a `time`
            dimension; a `(y, x)` array gains it with length one.
        nodata: Stored value that marks a missing pixel, written as CF
            `_FillValue`.
        class_map: Stored value mapped to class name, written as flags.
        color_map: Stored value mapped to display colour; needs `class_map`.
        crs_coord_name: Name of the CRS coordinate, as for odc's `wrap_xr`.
        always_yx: Name the spatial dimensions `y`, `x` whatever the CRS.
        dims: Names of every dimension, as for odc's `wrap_xr`.
        axis: Position of the y axis, as for odc's `wrap_xr`.
        **attrs: Other attributes to set on the DataArray.

    Returns:
        DataArray on `grid`.

    Examples:
        >>> predicted = gs.wrap_raster(
        ...     class_ids, image.gs.geobox, name="class_id", nodata=255,
        ...     class_map={0: "water", 1: "trees"},
        ... )
        >>> predicted.dims
        ('y', 'x')
    """
    if not isinstance(pixels, np.ndarray | da.Array):
        pixels = np.asarray(pixels)

    # odc reads a scalar time only as str or datetime; a 1-D index covers every label.
    if time is not None:
        time = pd.DatetimeIndex(np.atleast_1d(np.asarray(time)))

    # odc reads a leading axis as time; GeoSave stacks bands there.
    if pixels.ndim == 3 and time is None and dims is None and axis is None:
        axis = 1
        dims = (BAND_DIMENSION, *grid.dimensions)

    raster = wrap_odc_xr(
        pixels,
        grid,
        time=time,
        nodata=None,
        crs_coord_name=crs_coord_name,
        always_yx=always_yx,
        dims=dims,
        axis=axis,
        **attrs,
    )
    raster = raster.rename(name)

    if nodata is not None:
        raster = raster.gs.write_nodata(nodata)

    if class_map is not None:
        raster = raster.gs.write_flags(class_map, color_map)

    return cast(DataArray, raster)
