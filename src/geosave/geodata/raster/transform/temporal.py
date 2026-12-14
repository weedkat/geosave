"""Composite a Dataset or a DataArray into native resample bins."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Literal

import xarray as xr

from geosave.geodata.conventions import BAND_DIMENSION
from geosave.geodata.utils.datetime import Freq, freq_offset
from geosave.typing import Raster

type Reducer = Literal[
    "mean", "median", "sum", "min", "max", "std", "var", "first", "last"
]

CELL_METHODS = {
    "first": "point",
    "last": "point",
    "min": "minimum",
    "max": "maximum",
    "mean": "mean",
    "median": "median",
    "sum": "sum",
    "std": "standard_deviation",
    "var": "variance",
}


type Interpolation = Literal["linear", "nearest"]


def complete_observations(raster: Raster, *, dim: str | None = None) -> xr.DataArray:
    """Find pixels with every requested band present in the same observation.

    Stored bands use their active fill code. Decoded series use NaN and
    ignore static variables that do not participate in the reduction.
    """
    if isinstance(raster, xr.DataArray):
        bands = [raster]
    else:
        bands = [
            band
            for band in raster.data_vars.values()
            if dim is None or dim in band.dims
        ]

    complete = None
    for band in bands:
        present = band.notnull()
        nodata = band.gs.nodata
        if nodata is not None:
            present = present & (band != nodata)
        if BAND_DIMENSION in present.dims:
            present = present.all(BAND_DIMENSION)
        complete = present if complete is None else complete & present

    if complete is None:
        raise ValueError("no measurement bands for observation selection")
    return complete


def composite(
    band: xr.DataArray,
    freq: Freq,
    method: Reducer,
    *,
    dim: str = "time",
    interpolation: Interpolation | None = None,
    min_count: int | None = None,
    closed: Literal["left", "right"] | None = None,
    label: Literal["left", "right"] | None = None,
    origin: str | datetime = "start_day",
    offset: str | timedelta | None = None,
) -> xr.DataArray:
    """Reduce one band into resample bins, each bin its cell.

    The accessor checks the band's packing and class semantics before calling
    this operation.
    """
    if dim not in band.dims:
        raise ValueError(f"composite requires a {dim!r} dimension")
    if interpolation not in (None, "linear", "nearest"):
        raise ValueError("interpolation must be None, 'linear' or 'nearest'")

    times = band.get_index(dim)
    if not times.is_monotonic_increasing:
        band = band.isel({dim: times.argsort(kind="stable")})

    if (
        method in ("first", "last")
        and BAND_DIMENSION in band.dims
        and band.dtype.kind == "f"
    ):
        band = band.where(complete_observations(band))

    alias = freq_offset(freq)
    if label is None and origin in ("end", "end_day"):
        label = "right"

    grouped = band.resample(
        {dim: alias}, closed=closed, label=label, origin=origin, offset=offset
    )
    if min_count is not None:
        if method != "sum":
            raise ValueError("min_count applies only to sum composites")
        reduced = grouped.sum(min_count=min_count, keep_attrs=True)
    else:
        reduced = getattr(grouped, method)(keep_attrs=True)
    if interpolation is not None and reduced.sizes[dim] > 1:
        if reduced.chunks:
            reduced = reduced.chunk({dim: -1})
        reduced = reduced.interpolate_na(dim=dim, method=interpolation)

    reduced = reduced.gs.write_time_bounds(alias, dim=dim, label=label)

    history = str(band.attrs.get("cell_methods", "")).strip()
    reduced.attrs["cell_methods"] = f"{history} {dim}: {CELL_METHODS[method]}".strip()
    if method == "var":
        reduced.attrs.pop("units", None)
    return reduced
