"""Group rasters on a shared calendar and stack results on `time`."""

from collections.abc import Iterable, Iterator
from typing import Literal, cast

import pandas as pd
import xarray as xr

from geosave.errors import RasterValidationError
from geosave.geodata.conventions import END_DATETIME, START_DATETIME, TIME_COORDINATE
from geosave.geodata.raster.utils.rasters import as_rasters
from geosave.geodata.utils.datetime import DateRange, Freq
from geosave.typing import NamedRasters, Raster, RasterLike


def _as_named_rasters(source: RasterLike) -> NamedRasters:
    """Use tree paths as names and the root path for a single raster."""
    if isinstance(source, xr.DataTree):
        return source.to_dict(relative=True)
    if isinstance(source, Raster):
        return {".": source}
    return source


def _restore_group[T: RasterLike](group: NamedRasters, source: T) -> T:
    """Return the selected observations in the source's container."""
    if isinstance(source, xr.DataTree):
        return cast("T", xr.DataTree.from_dict(group, name=source.name))
    if isinstance(source, Raster):
        return cast("T", group["."])
    return cast("T", group)


def _bucket_positions(
    rasters: NamedRasters, freq: Freq, keep: Literal["first", "last"]
) -> pd.DataFrame | None:
    """Select one source position per bucket and dated raster, or None for static inputs."""
    positions = []
    for name, raster in rasters.items():
        times = raster.gs.times
        if times is not None:
            positions.append(pd.DataFrame({name: range(len(times))}, index=times))

    if not positions:
        return None

    # Resample once so even multi-month buckets start in the same month for
    # every sensor. Each column keeps its own first or last observation.
    groups = pd.concat(positions).resample(freq)
    return groups.last() if keep == "last" else groups.first()


def _temporal_windows(
    positions: pd.DataFrame,
    size: int,
    stride: int,
    missing: Literal["skip", "raise"],
) -> list[slice]:
    """Find complete windows, rejecting gaps before the first group is yielded."""
    incomplete = cast("pd.Series", positions.isna().any(axis=1))
    windows = []
    for start in range(0, len(positions) - size + 1, stride):
        window = slice(start, start + size)
        gaps = incomplete.iloc[window]
        if not gaps.any():
            windows.append(window)
        elif missing == "raise":
            dates = pd.DatetimeIndex(gaps.index)
            labels = [date.strftime("%Y-%m-%d") for date in dates[gaps]]
            raise ValueError(
                f"the temporal window from {dates[0]:%Y-%m-%d} has "
                f"incomplete {dates.freqstr} buckets {labels}. "
                "Supply the missing observations or pass missing='skip'"
            )

    return windows


def _select_observations(
    rasters: NamedRasters, positions: pd.DataFrame
) -> dict[str, Raster]:
    """Select each dated raster at its own positions, keeping static rasters intact."""
    group = dict(rasters)
    for name, raster in rasters.items():
        if name not in positions:
            continue

        indexes = positions[name].to_numpy(dtype=int)
        # A single observation keeps its date as a scalar coordinate.
        index = indexes[0] if len(indexes) == 1 else indexes
        group[name] = raster.isel({TIME_COORDINATE: index})

    return group


def iter_temporal[T: RasterLike](
    rasters: T | Iterable[T],
    freq: Freq = "D",
    *,
    size: int = 1,
    stride: int = 1,
    keep: Literal["first", "last"] = "last",
    missing: Literal["skip", "raise"] = "skip",
) -> Iterator[T]:
    """Yield one group of rasters per complete temporal window without reading pixels.

    A window spans consecutive calendar buckets. A group contains one
    observation per bucket from each dated raster, plus all static inputs.
    Sensors share the calendar and keep their own observation dates.
    Grouping preserves the spatial extent and leaves pixel values unchanged.

    ```text
    buckets   | Jan | Feb | Mar | Apr |   freq="MS", size=2, stride=1
    window 1  [ Jan   Feb ]
    window 2        [ Feb   Mar ]
    window 3              [ Mar   Apr ]
    ```

    To combine observations or fill gaps first, use `series.gs.composite`.

    Args:
        rasters: A DataArray, Dataset, DataTree or mapping of named rasters.
            An iterable of these is processed one source at a time, in order.
        freq: Bucket frequency as a pandas offset alias, such as `"MS"` for
            calendar months. Defaults to daily.
        size: Number of consecutive buckets in a window.
        stride: Number of buckets between window starts.
        keep: Select the first or last observation per raster in each bucket.
        missing: Skip windows missing any dated input in any bucket, or
            raise before yielding the first group for that source.

    Yields:
        The input container with each dated raster selected along `time`.
        A single observation has a scalar time coordinate. Multiple
        observations retain the time dimension. A source with no time
        dimension passes through once.

    Raises:
        ValueError: A window is incomplete and `missing="raise"`.
        TypeError: A `time` dimension does not hold datetimes.

    Examples:
        >>> groups = gs.iter_temporal(rasters, freq="MS", size=2)
        >>> chipper = gs.RasterChipper(groups, size=256)
    """
    for source in as_rasters(rasters):
        inputs = _as_named_rasters(source)
        positions = _bucket_positions(inputs, freq, keep)
        if positions is None:
            yield source
            continue

        for window in _temporal_windows(positions, size, stride, missing):
            group = _select_observations(inputs, positions.iloc[window])
            yield _restore_group(group, source)


def group_timespan(group: NamedRasters) -> DateRange | None:
    """Span the earliest start and latest end across dated inputs in a group."""
    spans = []
    for raster in group.values():
        span = raster.gs.timespan
        if span is not None:
            spans.append(span)

    if not spans:
        return None

    return min(start for start, _ in spans), max(end for _, end in spans)


def stack_temporal[T: (xr.DataArray, xr.Dataset)](
    rasters: list[T], timespans: list[DateRange | None]
) -> T:
    """Stack one result per temporal group along `time` in input order.

    Each time label is the start of the corresponding timespan. The
    `start_datetime` and `end_datetime` coordinates retain both endpoints
    even if the operation that produced each result removed its time axis.

    Args:
        rasters: DataArrays or Datasets of the same type on the same grid
            with matching spatial dimensions.
        timespans: One (start, end) pair per raster, or `[None]` for a
            single timeless raster.

    Returns:
        The stacked raster of the same type, or a single timeless raster unchanged.

    Raises:
        ValueError: No rasters, mismatched counts or a missing timespan
            among multiple rasters.
        RasterValidationError: The grids or spatial dimension names differ.

    Examples:
        >>> groups = list(gs.iter_temporal(scene, freq="MS", size=2))
        >>> means = [group.mean("time") for group in groups]
        >>> gs.stack_temporal(means, [group.gs.timespan for group in groups])
    """
    if not rasters:
        raise ValueError("no rasters to stack")

    first = rasters[0]
    if len(rasters) == 1 and timespans == [None]:
        return first

    dated: list[T] = []
    for raster, timespan in zip(rasters, timespans, strict=True):
        if timespan is None:
            raise ValueError("a timeless raster cannot be stacked with others")

        raster.gs.validate()
        if (
            raster.gs.geobox != first.gs.geobox
            or raster.gs.spatial_dims != first.gs.spatial_dims
        ):
            raise RasterValidationError(
                f"The raster for {timespan[0]:%Y-%m-%d} must use the same grid "
                "and spatial dimension names as the first raster."
            )

        start, end = pd.Timestamp(timespan[0]), pd.Timestamp(timespan[1])
        raster = raster.expand_dims(time=[start])
        raster = raster.assign_coords(
            {START_DATETIME: ("time", [start]), END_DATETIME: ("time", [end])}
        )
        dated.append(raster)

    # xarray overloads concat separately for homogeneous lists of each type.
    groups = cast("list[xr.DataArray] | list[xr.Dataset]", dated)
    return cast("T", xr.concat(groups, dim="time", join="exact"))
