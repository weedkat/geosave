"""CF codecs: the structure GeoSave stores in netCDF and Zarr files.

start/end coordinates  <-> CF time bounds (netCDF only; Zarr keeps them)
spatial dims and CRS   <-> `axis`, `standard_name`, `grid_mapping`
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
import odc.geo.xr  # noqa: F401 registers .odc
import pandas as pd
import xarray as xr

from geosave.geodata.conventions import END_DATETIME, START_DATETIME
from geosave.geodata.raster.transform.packing import decode_pixels, prepare_for_storage

type VariableEncodings = Mapping[str, Mapping[str, Any]]

# A raster's spatial dimensions, in the order `gs.spatial_dims` names them.
_AXES: tuple[Literal["Y"], Literal["X"]] = ("Y", "X")
# A boundary variable's vertex dimension, named as cf-xarray's add_bounds does.
_BOUNDS_DIMENSION = "bounds"
# Encoding for written time when it states none: exact for nanosecond labels.
_TIME_UNITS = "nanoseconds since 1970-01-01"
_TIME_CALENDAR = "proleptic_gregorian"


def _to_nanoseconds(values: np.ndarray) -> np.ndarray:
    """Convert one datetime block, raising if a date would overflow."""
    dates = pd.DatetimeIndex(values.ravel()).as_unit("ns")

    return dates.to_numpy().reshape(values.shape)


def encode_time_bounds(raster: xr.Dataset, encoding: VariableEncodings) -> xr.Dataset:
    """Replace start/end coordinates with a CF boundary variable before writing.

    The boundary variable is `{time}_bounds(time, bounds)`, named by `time`'s
    `bounds` attr. Both share the time coordinate's units, calendar and
    dtype (CF §7.1).

    Args:
        raster: Dataset about to be written.
        encoding: Storage options by variable name. The new bounds variable
            can have its own compression and chunk sizes.

    Returns:
        Dataset with `{time}_bounds` in place of `start_datetime` and
        `end_datetime`, or `raster` unchanged when it states no cells.

    Raises:
        ValueError: `time` already names another boundary variable, so the
            raster states its cells twice.
    """
    time = raster.gs.time_coordinate
    if time is None or START_DATETIME not in raster.coords:
        return raster

    stated = time.attrs.get("bounds", time.encoding.get("bounds"))
    if stated is not None and stated in raster.variables:
        raise ValueError(
            f"time names CF bounds {stated!r} and the raster also states "
            "start_datetime/end_datetime; drop one of them before writing"
        )

    # Xarray can encode coarser datetime64 values as NaT with nanosecond units.
    units = time.encoding.get("units", _TIME_UNITS)
    encoded = raster.copy(deep=False)
    if units.startswith("nanoseconds since "):
        for key in (time.name, START_DATETIME, END_DATETIME):
            coord = raster[key]
            if coord.dtype.kind == "M" and coord.dtype != "datetime64[ns]":
                encoded[key] = xr.apply_ufunc(
                    _to_nanoseconds,
                    coord.variable,
                    dask="parallelized",
                    output_dtypes=["datetime64[ns]"],
                    keep_attrs=True,
                )
                encoded[key].encoding = dict(coord.encoding)

    # A scalar endpoint applies to every observation in the time coordinate.
    starts = encoded[START_DATETIME].variable.set_dims(time.sizes)
    ends = encoded[END_DATETIME].variable.set_dims(time.sizes)
    cells = xr.Variable.concat([starts, ends], _BOUNDS_DIMENSION)
    cells = cells.transpose(*time.dims, _BOUNDS_DIMENSION)
    name = f"{time.name}_bounds"
    cells.encoding = dict(encoding.get(name, {}))

    encoded = encoded.drop_vars([START_DATETIME, END_DATETIME])
    encoded = encoded.assign_coords({name: cells})
    time_encoding = {
        "units": units,
        "calendar": time.encoding.get("calendar", _TIME_CALENDAR),
        # Lazy datetimes encode only with both units and dtype prescribed.
        "dtype": time.encoding.get("dtype", "int64"),
    }

    encoded[time.name].attrs["bounds"] = name
    for variable in (time.name, name):
        encoded[variable].encoding.update(time_encoding)

    return encoded


def decode_time_bounds(raster: xr.Dataset) -> xr.Dataset:
    """Replace a CF time boundary variable with start/end coordinates after reading.

    The boundary variable is the one `time`'s `bounds` reference names, in
    attrs or, after `decode_coords="all"`, in encoding; any name and vertex
    dimension are accepted.

    Args:
        raster: Dataset as a reader opened it.

    Returns:
        Dataset with `start_datetime` and `end_datetime` in place of the
        boundary variable, or `raster` unchanged when time states none.
    """
    time = raster.gs.time_coordinate
    if time is None:
        return raster

    name = time.attrs.get("bounds", time.encoding.get("bounds"))
    if name is None or name not in raster.variables:
        return raster

    cells = raster[name]
    vertex = [dim for dim in cells.dims if dim not in time.dims][0]
    decoded = (
        raster.copy()
        .drop_vars(name)
        .assign_coords(
            {
                START_DATETIME: cells.isel({vertex: 0}, drop=True).variable,
                END_DATETIME: cells.isel({vertex: 1}, drop=True).variable,
            }
        )
    )

    decoded[time.name].attrs.pop("bounds", None)
    decoded[time.name].encoding.pop("bounds", None)

    return decoded


def axis_standard_name(raster: xr.Dataset, axis: Literal["Y", "X"]) -> str | None:
    """Return the CF `standard_name` of a spatial axis on the raster's CRS.

    Args:
        raster: Dataset whose CRS decides the name.
        axis: The axis to name.

    Returns:
        `latitude`/`longitude` on a geographic CRS, the projection coordinate
        names on a projected one, or None without a CRS or for pixel axes
        on a rotated grid.
    """
    grid = raster.gs.geobox
    if grid is None or grid.crs is None or not grid.axis_aligned:
        return None

    if grid.crs.geographic:
        return "latitude" if axis == "Y" else "longitude"
    return f"projection_{axis.lower()}_coordinate"


def encode_spatial_axes(raster: xr.Dataset) -> xr.Dataset:
    """Write CF axis metadata and grid mapping links before writing.

    In memory ODC finds spatial axes by name and the CRS coordinate by its
    attrs; files carry `axis` and `standard_name` (CF §4), each variable's
    `grid_mapping` (CF §5.6), and no `_FillValue` on coordinates (CF §5).

    Args:
        raster: Dataset about to be written.

    Returns:
        Shallow copy whose spatial coordinates carry CF attrs, or `raster`
        unchanged without spatial dimensions.
    """
    dims = raster.gs.spatial_dims
    if dims is None:
        return raster

    encoded = raster.copy(deep=False)
    for dim, axis in zip(dims, _AXES, strict=True):
        if dim not in encoded.coords:
            continue

        coord = encoded[dim].variable
        coord.attrs = {**coord.attrs, "axis": axis}
        standard_name = axis_standard_name(raster, axis)
        if standard_name is not None:
            coord.attrs["standard_name"] = standard_name
        coord.encoding = {**coord.encoding, "_FillValue": None}

    crs_coord = raster.odc.crs_coord
    if crs_coord is None:
        return encoded

    # As an attr the link survives an `encoding=` the caller passes to the writer.
    for variable in encoded.data_vars.values():
        if set(dims) <= set(variable.dims):
            variable.encoding.pop("grid_mapping", None)
            variable.attrs["grid_mapping"] = str(crs_coord.name)
    return encoded


def decode_spatial_axes(raster: xr.Dataset) -> xr.Dataset:
    """Drop the CF axis attrs `encode_spatial_axes` writes, after reading.

    They restate what the dimension names and the CRS already say, so a file
    reads back as the raster that was written. An attr stating anything else
    is the file's own and stays.

    Args:
        raster: Dataset as a reader opened it.

    Returns:
        Shallow copy without the derived axis attrs, or `raster` unchanged
        without spatial dimensions.
    """
    dims = raster.gs.spatial_dims
    if dims is None:
        return raster

    decoded = raster.copy(deep=False)
    for dim, axis in zip(dims, _AXES, strict=True):
        if dim not in decoded.coords:
            continue

        coord = decoded[dim].variable
        derived = {"axis": axis, "standard_name": axis_standard_name(raster, axis)}
        kept = {}
        for key, value in coord.attrs.items():
            if key not in derived or derived[key] != value:
                kept[key] = value
        coord.attrs = kept

    return decoded


def with_variable_encodings(
    raster: xr.Dataset, encoding: VariableEncodings
) -> xr.Dataset:
    """Replace storage settings on a shallow copy of this group's variables.

    Apply the caller's settings before preparing the bands. For example,
    a new storage dtype replaces the dtype recorded when decoding pixels.
    A tree shares the mapping across groups, so skip names absent here.
    """
    group = raster.copy(deep=False)
    for name, settings in encoding.items():
        if name in group.variables:
            group[name].encoding = dict(settings)

    return group


def encode_packing(raster: xr.Dataset) -> xr.Dataset:
    """Prepare all bands for a CF writer in one Dataset update, keeping pixels lazy."""
    bands = {
        name: prepare_for_storage(band).variable
        for name, band in raster.data_vars.items()
    }
    return raster.assign(bands)


def encodings_for_group(
    group: xr.Dataset, encoding: VariableEncodings
) -> dict[str, dict[str, Any]]:
    """Return the named variables' final storage settings for xarray.

    xarray validates explicit `encoding=` entries. Pass the prepared
    settings, including any derived fill value, only for names the caller
    supplied. Other variables may carry reader fields such as `source`
    that the writer rejects in an explicit encoding.
    """
    return {
        name: dict(group.variables[name].encoding)
        for name in encoding
        if name in group.variables
    }


def reject_unmatched_encodings(unmatched: set[str]) -> None:
    """Fail before writing if any key in `encoding=` matched no stored variable."""
    if unmatched:
        raise KeyError(f"Unknown stored variables in encoding: {sorted(unmatched)}")


def encode_netcdf_group(raster: xr.Dataset, encoding: VariableEncodings) -> xr.Dataset:
    """Prepare a group's bands, observation bounds and spatial axes for NetCDF."""
    group = with_variable_encodings(raster, encoding)
    group = encode_packing(group)
    group = encode_time_bounds(group, encoding)

    return encode_spatial_axes(group)


def decode_netcdf_group(group: xr.Dataset, *, mask_and_scale: bool) -> xr.Dataset:
    """Restore axes and observation periods, optionally decoding stored pixels."""
    raster = decode_spatial_axes(group)
    raster = decode_time_bounds(raster)

    if mask_and_scale:
        raster = decode_pixels(raster)

    return raster
