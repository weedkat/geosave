"""Prepare CF metadata for NetCDF and Zarr and guard integer raster writes."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np
import odc.geo.xr  # noqa: F401 registers .odc
import xarray as xr
from xarray.coding.common import lazy_elemwise_func, unpack_for_decoding

from geosave.geodata.conventions import (
    END_DATETIME,
    PACKING_KEYS,
    START_DATETIME,
    TIME_COORDINATE,
)

type VariableEncodings = Mapping[str, Mapping[str, Any]]

# NetCDF files hold a raster's periods in this variable, as CF describes them.
_TIME_BOUNDS = "time_bnds"


def write_time_bounds(raster: xr.Dataset) -> xr.Dataset:
    """Combine the start and end of each period into the CF bounds of `time`.

    Raises:
        ValueError: The Dataset already has another `time_bnds` variable.
    """
    if not {TIME_COORDINATE, START_DATETIME, END_DATETIME} <= raster.coords.keys():
        return raster
    if _TIME_BOUNDS in raster.variables:
        raise ValueError(
            f"NetCDF stores the observation periods in {_TIME_BOUNDS!r}. "
            "Rename the variable of that name first."
        )

    edges = [raster[START_DATETIME].variable, raster[END_DATETIME].variable]
    bounds = xr.Variable.concat(edges, dim="nv").transpose(..., "nv")
    raster = raster.drop_vars([START_DATETIME, END_DATETIME])
    raster = raster.assign({_TIME_BOUNDS: bounds})
    raster[TIME_COORDINATE].attrs["bounds"] = _TIME_BOUNDS
    return raster


def write_metadata(raster: xr.Dataset, encoding: VariableEncodings) -> xr.Dataset:
    """Set CF axes, grid mappings and band attributes for the requested dtypes."""
    raster = raster.copy(deep=False)
    for name, settings in encoding.items():
        if name in raster.variables:
            raster[name].encoding = dict(settings)

    for coord, fields in _axes(raster):
        coord.attrs.update(fields)
        coord.encoding["_FillValue"] = None

    for coord in raster.coords.values():
        name = coord.attrs.get("bounds")
        if name in raster.variables:
            _share_time_units(raster, [coord, raster[name]])
        else:
            # Selecting bands leaves their bounds behind.
            coord.attrs.pop("bounds", None)

    if {TIME_COORDINATE, START_DATETIME, END_DATETIME} <= raster.coords.keys():
        names = (TIME_COORDINATE, START_DATETIME, END_DATETIME)
        _share_time_units(raster, [raster[name] for name in names])

    spatial = set(raster.gs.spatial_vars)
    crs = raster.odc.crs_coord if spatial else None
    for name, band in raster.data_vars.items():
        array = band.copy(deep=False)

        # xarray refuses a field in both places. Attrs describe the current pixels.
        for key in PACKING_KEYS:
            if key in array.attrs:
                array.encoding.pop(key, None)
        array.gs.nodata = array.gs.nodata

        if crs is not None and name in spatial:
            array.encoding.pop("grid_mapping", None)
            array.attrs["grid_mapping"] = str(crs.name)

        raster[name] = _guard_integer_write(array).variable

    return raster


def _share_time_units(raster: xr.Dataset, dates: list[xr.DataArray]) -> None:
    """Encode labels and their periods in one unit, as CF requires of bounds.

    Xarray picks units per variable and cannot infer them for lazy dates.
    """
    if any(array.dtype.kind != "M" for array in dates) or "units" in dates[0].encoding:
        return

    dtype = np.result_type(*(array.dtype for array in dates))
    unit = {"s": "seconds", "ms": "milliseconds", "us": "microseconds"}.get(
        np.datetime_data(dtype)[0], "nanoseconds"
    )
    for array in dates:
        encoding = array.encoding | {
            "units": f"{unit} since 1970-01-01",
            "calendar": "proleptic_gregorian",
            "dtype": "int64",
        }
        variable = array.variable.astype(dtype)
        variable.encoding = encoding
        # A DataArray would bring back the other date's original encoding.
        raster[array.name] = variable


def _guard_integer_write(array: xr.DataArray) -> xr.DataArray:
    """Check for missing values lazily when writing integers without a fill code."""
    if (
        array.dtype.kind == "f"
        and np.dtype(array.encoding.get("dtype", array.dtype)).kind in "iu"
        and array.gs.nodata is None
        and array.encoding.get("_FillValue") is None
        and "missing_value" not in array.encoding
    ):
        # Check each block as the writer reads it, before xarray can cast NaN
        # to a valid class ID. This also keeps unchunked file reads lazy.
        _, data, _, _ = unpack_for_decoding(array.variable)
        checked = lazy_elemwise_func(data, _require_finite, array.dtype)
        return array.copy(deep=False, data=checked)
    return array


def _require_finite(values: np.ndarray) -> np.ndarray:
    """Reject missing values when no integer fill code is available."""
    if not np.isfinite(values).all():
        raise ValueError(
            "Missing values need an integer fill code. "
            "Choose an unused code for band.encoding['_FillValue'] before writing."
        )
    return values


def restore_bounds(raster: xr.Dataset) -> xr.Dataset:
    """Split the CF bounds of `time` into the start and end of each period.

    `decode_coords="all"` turns bounds into coordinates and moves the `bounds`
    attribute into the encoding. Bounds of other coordinates return to the
    data variables.
    """
    raster = raster.copy(deep=False)
    others = []
    periods = None
    for coord in raster.coords.values():
        name = coord.encoding.pop("bounds", None)
        if name not in raster.coords:
            continue
        if coord.name == TIME_COORDINATE and raster[name].dtype.kind == "M":
            periods = raster[name].variable
            raster = raster.drop_vars(name)
        else:
            coord.attrs["bounds"] = name
            others.append(name)

    raster = raster.reset_coords(others)
    if periods is None:
        return raster

    # The dates are as small as the time index, which xarray reads on opening.
    periods = periods.compute()
    for name, edge in ((START_DATETIME, 0), (END_DATETIME, 1)):
        dates = periods[..., edge]
        # Chunk and compression settings belong to the two-dimensional bounds.
        dates.encoding = {
            key: value
            for key, value in periods.encoding.items()
            if key in ("units", "calendar", "dtype")
        }
        raster = raster.assign_coords({name: dates})
    return raster


def drop_axis_attrs(raster: xr.Dataset) -> xr.Dataset:
    """Remove only the axis attributes already implied by the raster grid."""
    raster = raster.copy(deep=False)
    for coord, fields in _axes(raster):
        for key, value in fields.items():
            if coord.attrs.get(key) == value:
                del coord.attrs[key]
    return raster


def _axes(raster: xr.Dataset) -> Iterator[tuple[xr.DataArray, dict[str, str]]]:
    """Pair each spatial coordinate with the CF fields implied by its grid."""
    dims = raster.gs.spatial_dims
    if dims is None:
        return

    # A picture without spatial coordinates has no grid but can be saved.
    grid = raster.odc.geobox
    names = (None, None)
    if grid is not None and grid.crs is not None and grid.axis_aligned:
        if grid.crs.geographic:
            names = ("latitude", "longitude")
        else:
            names = ("projection_y_coordinate", "projection_x_coordinate")

    for dim, axis, name in zip(dims, ("Y", "X"), names, strict=True):
        if dim in raster.coords:
            fields = {"axis": axis}
            if name is not None:
                fields["standard_name"] = name
            yield raster.coords[dim], fields


def standalone_tree(tree: xr.DataTree) -> xr.DataTree:
    """Keep inherited scalar coordinates when a selected subtree becomes a file."""
    if tree.parent is None:
        return tree
    # Native tree mapping inherits indexes only. The new root also needs
    # non-index coordinates such as a scalar observation time.
    return xr.DataTree(tree.to_dataset(inherit="all_coords"), children=tree.children)


def write_encodings(
    raster: xr.Dataset | xr.DataTree, encoding: VariableEncodings
) -> dict[str, Any]:
    """Collect final settings for the variables xarray should validate on write.

    Use the prepared variables so generated bounds, grid mappings and fill
    values survive xarray's replacement of each explicitly named encoding.
    """
    if not encoding:
        return {}

    if isinstance(raster, xr.Dataset):
        return {name: raster.variables[name].encoding for name in encoding}

    unmatched = set(encoding)
    by_path = {}
    for node in raster.subtree:
        variables = node.variables
        by_path[node.path] = {
            name: variables[name].encoding for name in encoding if name in variables
        }
        unmatched.difference_update(by_path[node.path])

    if unmatched:
        raise KeyError(f"Unknown stored variables in encoding: {sorted(unmatched)}")

    return by_path
