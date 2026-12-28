"""Split named rasters into temporal windows and join the results into a series."""

from collections.abc import Iterator, Mapping
from typing import Literal, cast

import numpy as np
import pandas as pd
import xarray as xr

from geosave.geodata.conventions import (
    END_DATETIME,
    START_DATETIME,
    TIME_COORDINATE,
)
from geosave.geodata.raster.xarray.utils.grid import common_geobox
from geosave.typing import Freq, Raster
from geosave.utils.timespan import Timespan


def iter_temporal_windows[T: Raster](
    rasters: Mapping[str, T],
    freq: Freq = "D",
    *,
    size: int = 1,
    stride: int = 1,
    keep: Literal["first", "last"] = "last",
    missing: Literal["skip", "raise"] = "skip",
) -> Iterator[dict[str, T]]:
    """Select one observation per dated input and calendar bucket.

    All inputs share a calendar. Each keeps its own acquisition dates and
    grid. Selection reads the time indexes and leaves raster values lazy.

    Args:
        rasters: DataArrays or Datasets keyed by input name.
        freq: Pandas offset alias, such as `"MS"` for calendar months.
        size: Number of consecutive buckets in a window.
        stride: Number of buckets between window starts.
        keep: Select the first or last acquisition in each bucket.
        missing: Skip windows missing a dated input in any bucket or raise
            before yielding the first window.

    Yields:
        A mapping for each complete window. One observation has a scalar
        date. Longer windows retain the time dimension. Inputs without a
        time dimension accompany every window or pass through once alone.

    Raises:
        ValueError: Size or stride is not positive, or a window is incomplete
            and `missing="raise"`.
        TypeError: A time dimension does not hold datetimes.

    Examples:
        >>> groups = gs.iter_temporal_windows({"image": image, "dem": dem}, "MS", size=2)
        >>> first = next(groups)
        >>> first["image"].sizes["time"]
        2
    """
    if size < 1 or stride < 1:
        raise ValueError("Temporal window size and stride must be positive")

    positions = []
    for name, raster in rasters.items():
        times = raster.indexes.get(TIME_COORDINATE)
        if times is not None:
            positions.append(pd.DataFrame({name: range(len(times))}, index=times))

    if not positions:
        yield dict(rasters)
        return

    # Resampling once gives every sensor the same origin, even for 2MS.
    calendar = pd.concat(positions).resample(freq)
    selected = calendar.first() if keep == "first" else calendar.last()

    # Report a gap before yielding any window.
    incomplete = cast("pd.Series", selected.isna().any(axis=1))
    windows = []
    for start in range(0, len(selected) - size + 1, stride):
        window = slice(start, start + size)
        gaps = incomplete.iloc[window]
        if not gaps.any():
            windows.append(window)
        elif missing == "raise":
            dates = pd.DatetimeIndex(gaps.index)
            labels = [date.strftime("%Y-%m-%d") for date in dates[gaps]]
            raise ValueError(
                f"The temporal window from {dates[0]:%Y-%m-%d} has "
                f"incomplete {dates.freqstr} buckets {labels}. "
                "Supply the missing observations or pass missing='skip'"
            )

    for window in windows:
        group = dict(rasters)
        for name, column in selected.iloc[window].items():
            indices = column.to_numpy(dtype=int)
            index = indices[0] if size == 1 else indices
            group[name] = cast("T", rasters[name].isel({TIME_COORDINATE: index}))
        yield group


def concat_temporal_windows[T: (xr.DataArray, xr.Dataset)](
    rasters: list[T], timespans: list[Timespan | None]
) -> T:
    """Concatenate one result per temporal window along `time` in input order.

    Each label is the start of its observation period. The `start_datetime`
    and `end_datetime` coordinates keep both endpoints.

    Args:
        rasters: DataArrays or Datasets of one type on the same grid, each
            without a time dimension.
        timespans: One timespan per raster or `[None]` for a single
            timeless raster.

    Returns:
        A time series of the same type or the single timeless raster unchanged.

    Raises:
        ValueError: No rasters, mismatched counts or a missing timespan
            among multiple rasters.
        xarray.AlignmentError: The grids or spatial dimension names differ.

    Examples:
        >>> pairs = [group["s2"] for group in gs.iter_temporal_windows({"s2": scene}, "MS", size=2)]
        >>> means = [pair[["red"]].mean("time") for pair in pairs]
        >>> series = gs.concat_temporal_windows(means, [pair.gs.timespan for pair in pairs])
    """
    if not rasters:
        raise ValueError("no rasters to stack")

    first = rasters[0]
    if len(rasters) == 1 and timespans == [None]:
        return first

    # Raises unless every raster can be joined on one grid.
    common_geobox(dict(enumerate(rasters)))

    dated: list[T] = []
    for raster, span in zip(rasters, timespans, strict=True):
        if span is None:
            raise ValueError("a timeless raster cannot be stacked with others")

        observation = raster.expand_dims({TIME_COORDINATE: [pd.Timestamp(span.start)]})
        start, end = np.array(tuple(span), dtype="datetime64[us]")
        observation = observation.assign_coords(
            {
                START_DATETIME: (TIME_COORDINATE, [start]),
                END_DATETIME: (TIME_COORDINATE, [end]),
            }
        )
        dated.append(cast("T", observation))

    # xarray overloads concat separately for each kind of homogeneous list.
    groups = cast("list[xr.DataArray] | list[xr.Dataset]", dated)
    return cast("T", xr.concat(groups, dim=TIME_COORDINATE, join="exact"))
