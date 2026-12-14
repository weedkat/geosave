"""Trace contiguous regions of equal value on one raster grid."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, cast

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from odc.geo.geobox import GeoBox
from rasterio.features import shapes
from shapely.geometry import shape

from geosave.geodata.conventions import DATETIME, GEOMETRY

from .packing import interpret_stored_pixels

if TYPE_CHECKING:
    from geosave.typing import GeoDataFrame

type Connectivity = Literal[4, 8]


def vectorize(
    flags: xr.DataArray,
    *,
    value_name: str,
    mask: xr.DataArray | np.ndarray | None,
    connectivity: Connectivity,
) -> GeoDataFrame:
    """Polygonize one raster plane with explicit validity and value identity."""
    flags.gs.validate()
    grid = cast("GeoBox", flags.gs.geobox)
    dims = flags.gs.spatial_dims
    if flags.ndim != 2 or tuple(flags.dims) != dims:
        raise ValueError(
            "vectorize needs one two-dimensional spatial plane on "
            f"{dims}; select extra dimensions from {flags.dims} first"
        )
    if flags.dtype.kind not in "biuf":
        raise ValueError(f"raster polygonization does not support dtype {flags.dtype}")

    legend = flags.gs.flags
    class_map = legend.class_map if legend is not None else None
    time = flags.gs.time_coordinate
    if time is not None and time.ndim:
        raise ValueError("vectorize needs a single time for the whole spatial plane")

    reserved = {GEOMETRY}
    if class_map is not None:
        reserved.add("class_name")
    if time is not None:
        reserved.add(DATETIME)
    if value_name in reserved:
        raise ValueError(f"value_name must not replace the {value_name} column")

    if isinstance(mask, xr.DataArray):
        mask.gs.validate()
        if mask.gs.geobox != grid:
            raise ValueError("mask must be on the exact flags grid")
        mask = mask.transpose(..., *mask.gs.spatial_dims)
    if mask is not None and mask.shape != flags.shape:
        raise ValueError(f"mask shape {mask.shape} does not match flags {flags.shape}")

    packing = flags.gs.packing
    values = flags.values
    valid = np.isfinite(values)
    if packing is not None:
        _, stored_valid = interpret_stored_pixels(values, packing)
        valid &= stored_valid
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)

    region_values, geometry = _polygonize(values, valid, grid, connectivity)
    regions = gpd.GeoDataFrame({value_name: region_values}, geometry=geometry)
    if class_map is not None:
        regions["class_name"] = regions[value_name].map(class_map)
    if time is not None:
        regions[DATETIME] = time.values[()]
    return cast("GeoDataFrame", regions)


def _polygonize(
    values: np.ndarray, valid: np.ndarray, grid: GeoBox, connectivity: Connectivity
) -> tuple[np.ndarray, gpd.GeoSeries]:
    """Trace integer regions and return the original values for their polygons."""
    # Rasterio can round wide integers and merge nearby floating-point values.
    # Give each distinct value an exact integer code only when needed.
    if np.can_cast(values.dtype, np.int32):
        # Rasterio 1.3 needs bool as uint8 and int8 as int16. Wider types stay put.
        dtype = np.promote_types(values.dtype, np.uint8)
        codes = values.astype(dtype, copy=False)
        unique_values = None
    else:
        codes, unique_values = pd.factorize(values.ravel())
        codes = codes.reshape(values.shape).astype("int32")

    polygons = []
    region_codes = []
    for polygon, code in shapes(
        codes, mask=valid, transform=grid.transform, connectivity=connectivity
    ):
        polygons.append(shape(polygon))
        region_codes.append(int(code))

    if unique_values is None:
        region_values = np.asarray(region_codes, dtype=values.dtype)
    else:
        region_values = np.asarray(unique_values).take(region_codes)

    # Diagonal neighbours can trace a self-touching ring.
    geometry = gpd.GeoSeries(polygons, crs=grid.crs).make_valid()
    return region_values, geometry
