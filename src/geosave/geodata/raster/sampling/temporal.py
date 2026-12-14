"""Sample rasters on a shared calendar and stack their predictions on `time`."""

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


def _restore_sample[T: RasterLike](sample: NamedRasters, source: T) -> T:
    """Return the selected observations in the source's container."""
    if isinstance(source, xr.DataTree):
        return cast("T", xr.DataTree.from_dict(sample, name=source.name))
    if isinstance(source, Raster):
        return cast("T", sample["."])
    return cast("T", sample)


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


def _sample_windows(
    positions: pd.DataFrame,
    size: int,
    stride: int,
    missing: Literal["skip", "raise"],
) -> list[slice]:
    """Find complete windows, rejecting gaps before the first sample is yielded."""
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
                f"the temporal sample from {dates[0]:%Y-%m-%d} has "
                f"incomplete {dates.freqstr} buckets {labels}. "
                "Supply the missing observations or pass missing='skip'"
            )

    return windows


def _select_observations(
    rasters: NamedRasters, positions: pd.DataFrame
) -> dict[str, Raster]:
    """Select each dated raster at its own positions, keeping static rasters intact."""
    sample = dict(rasters)
    for name, raster in rasters.items():
        if name not in positions:
            continue

        indexes = positions[name].to_numpy(dtype=int)
        # A single observation keeps its date as a scalar coordinate.
        index = indexes[0] if len(indexes) == 1 else indexes
        sample[name] = raster.isel({TIME_COORDINATE: index})

    return sample


def iter_samples[T: RasterLike](
    rasters: T | Iterable[T],
    freq: Freq,
    *,
    size: int = 1,
    stride: int = 1,
    keep: Literal["first", "last"] = "last",
    missing: Literal["skip", "raise"] = "skip",
) -> Iterator[T]:
    """Yield the temporal samples of each raster, in input order, without reading pixels.

    ```text
    buckets           |  Jan  |  Feb  |  Mar  |  Apr  |     freq "MS"; each keeps one observation
    sample 1          [  Jan     Feb  ]                    size 2
    sample 2                  [  Feb     Mar  ]            stride 1
    sample 3                          [  Mar     Apr  ]
    ```

    To blend observations or fill empty buckets, composite first with
    `series.gs.composite(freq, method, interpolation=...)`. Named rasters and
    DataTree nodes share one calendar. For example, if Sentinel-2 starts in
    January and Sentinel-1 in February, `"2MS"` groups January and February
    together. Each sensor keeps its own observation date. Static inputs,
    such as a label, accompany every sample.
    A raster without any `time` dimension, such as a DEM or one GeoTIFF, is
    its own one temporal sample. A sample of one bucket is one observation,
    dated by a scalar `time` coordinate as one GeoTIFF is; a model reads it
    as one image.

    Args:
        rasters: A raster, raster tree or mapping of named rasters, or an
            iterable of these. A complete bucket has a time label from every
            dated raster.
        freq: Bucket length as a pandas offset alias, such as "MS".
        size: Number of consecutive buckets in a temporal sample.
        stride: Number of buckets between the starts of temporal samples.
        keep: Which observation to select when several fall in a bucket.
        missing: `"skip"` leaves out a temporal sample with an incomplete bucket;
            `"raise"` refuses the raster before yielding any of its samples.

    Yields:
        One native raster per temporal sample: each dated node with `size`
        observations along `time`, or its one observation when `size` is 1.

    Raises:
        ValueError: A temporal sample has an incomplete bucket under
            `missing="raise"`.
        TypeError: A `time` dimension does not hold datetimes.

    Examples:
        >>> samples = gs.iter_samples(tree, "MS", size=2)
        >>> chipper = gs.RasterChipper(samples, size=256)

        >>> chip = chipper[0]
        >>> location = chipper.locations[0]
    """
    for source in as_rasters(rasters):
        inputs = _as_named_rasters(source)
        positions = _bucket_positions(inputs, freq, keep)
        if positions is None:
            yield source
            continue

        for window in _sample_windows(positions, size, stride, missing):
            sample = _select_observations(inputs, positions.iloc[window])
            yield _restore_sample(sample, source)


def stack_samples(
    predictions: list[xr.Dataset], timespans: list[DateRange | None]
) -> xr.Dataset:
    """Stack each temporal sample's prediction along `time`, dated by the sample: the inverse of `iter_samples`.

    ```text
    predictions       [ (y, x) Jan-Feb,  (y, x) Feb-Mar ]
    stacked           (time, y, x)   time = [Jan, Feb]   start_datetime, end_datetime
    ```

    A sample's label is the start of its timespan; `start_datetime` and
    `end_datetime` hold the whole timespan. A single timeless prediction is
    returned without `time`.

    Args:
        predictions: One prediction per temporal sample, in sample order,
            all on the same grid and with matching spatial dimension names.
        timespans: Each sample's timespan, None for a timeless sample.

    Returns:
        The predictions along `time`, or the one timeless prediction.

    Raises:
        ValueError: No sample was predicted, or a timeless sample is among several.
        RasterValidationError: Dated predictions do not share one grid and
            the same spatial dimensions.

    Examples:
        >>> gs.stack_samples(predictions, [sample.gs.timespan for sample in samples])
    """
    if not predictions:
        raise ValueError("no temporal sample was predicted")

    first = predictions[0]
    if timespans == [None]:
        return first

    dated: list[xr.Dataset] = []
    for prediction, timespan in zip(predictions, timespans, strict=True):
        if timespan is None:
            raise ValueError("a timeless sample cannot be stacked with others")

        prediction.gs.validate()
        if (
            prediction.gs.geobox != first.gs.geobox
            or prediction.gs.spatial_dims != first.gs.spatial_dims
        ):
            raise RasterValidationError(
                f"The prediction for {timespan[0]:%Y-%m-%d} must use the same grid "
                "and spatial dimension names as the first prediction."
            )

        start, end = pd.Timestamp(timespan[0]), pd.Timestamp(timespan[1])
        prediction = prediction.expand_dims(time=[start])
        prediction = prediction.assign_coords(
            {START_DATETIME: ("time", [start]), END_DATETIME: ("time", [end])}
        )
        dated.append(prediction)

    return xr.concat(dated, dim="time", join="exact")
