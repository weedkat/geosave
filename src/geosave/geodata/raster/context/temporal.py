"""Readers of a raster's dates: one value per frame."""

import xarray as xr

import numpy as np
import pandas as pd


from geosave.typing import Raster, RasterLike
from .typing import DayOfYear, Hour, Time, Week, Year


def _read_timeline(
    raster: RasterLike,
) -> pd.DatetimeIndex:
    """Return the date of each frame: the `time` axis, else one scalar date.

    A single observation dates itself with a scalar `time` coordinate; it is
    one frame of context, though it forms no axis to sample.

    Raises:
        ValueError: Dated tree leaves hold different labels, or the raster has
            neither a `time` dimension nor one scalar date.
    """
    if not isinstance(raster, Raster | xr.DataTree):
        timeline = None
        for name, member in raster.items():
            if member.gs.time_coordinate is None:
                continue
            dates = _read_timeline(member)
            if timeline is not None and not timeline.equals(dates):
                raise ValueError(f"raster {name!r} has its own time labels")
            timeline = dates
        if timeline is None:
            raise ValueError("time context needs a dated raster")
        return timeline

    times = raster.gs.times
    if times is not None:
        return times

    time = raster.gs.time_coordinate
    if time is None or time.ndim != 0:
        raise ValueError(
            "time context needs a datetime `time` dimension or one scalar date"
        )
    return pd.DatetimeIndex([time.values])


def read_time(
    raster: RasterLike,
) -> Time[np.ndarray]:
    """Return int64 nanoseconds since 1970 of each frame, shaped `(time,)`."""
    # `asi8` counts in the index's own unit; the contract is nanoseconds.
    return _read_timeline(raster).as_unit("ns").asi8.copy()


def read_year(
    raster: RasterLike,
) -> Year[np.ndarray]:
    """Return int64 year of each frame, shaped `(time,)`."""
    return _read_timeline(raster).to_series().dt.year.to_numpy(dtype="int64")


def read_day_of_year(
    raster: RasterLike,
) -> DayOfYear[np.ndarray]:
    """Return int64 day of year of each frame, from 1, shaped `(time,)`."""
    return _read_timeline(raster).to_series().dt.dayofyear.to_numpy(dtype="int64")


def read_week(
    raster: RasterLike,
) -> Week[np.ndarray]:
    """Return int64 ISO week of each frame, shaped `(time,)`."""
    return _read_timeline(raster).isocalendar().week.to_numpy(dtype="int64")


def read_hour(
    raster: RasterLike,
) -> Hour[np.ndarray]:
    """Return int64 hour of each frame, shaped `(time,)`."""
    return _read_timeline(raster).to_series().dt.hour.to_numpy(dtype="int64")
