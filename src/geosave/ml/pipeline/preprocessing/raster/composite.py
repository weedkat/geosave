"""Reduce each selected raster's observations into calendar bins."""

from datetime import datetime, timedelta
from typing import Literal, cast

import numpy as np
import pandas as pd
import xarray as xr
from pandas.tseries.frequencies import to_offset

from geosave.geodata.conventions import BAND_DIMENSION
from geosave.geodata.raster.xarray.utils.grid import common_geobox
from geosave.typing import Freq, Interpolation, NamedRasters, Raster, Reducer

from .base import RasterStep, same_times


class Composite(RasterStep):
    """Reduce selected Datasets and DataArrays into the same calendar bins.

    A single call uses one calendar and reducer for all dated targets
    and keeps their shared intervals. Separate calls can use different
    reducers and may produce different dates. Check labels and bounds
    before stacking those results. The step also updates the mask keys
    listed in `mask_sources`.

    Decode stored nodata before reduction. At each pixel, `"first"` and
    `"last"` select the earliest or latest observation with all dated bands
    present for that input. Masks follow the same observation. A raster
    without `dim`, such as a static elevation, passes through.

    Args:
        freq: Pandas offset alias, such as "MS".
        method: Native reducer. Class IDs permit only first or last.
        dim: Datetime dimension to resample.
        interpolation: Fill interior pixel gaps after reduction. None keeps gaps.
        closed: Inclusive bin edge, following native resample defaults.
        label: Bin label edge, following native resample defaults.
        origin: Native resample origin.
        offset: Shift applied to the origin.
        targets: Names of the measurements to composite. Defaults to `["image"]`.
        mask_sources: Boolean raster keys and the measurements they follow.
            For example, {"clouds": "s2"} reduces clouds on the same dates as s2.
        exclude: Mask names requested on the selected inputs. Skip a pixel
            when any listed mask for its source is True. By default all
            measurements participate. For statistical reducers, each output
            mask flags bins with no unflagged measurement left. A pixel with
            no observation stays flagged even if interpolation fills it.
            With exclusions, even sums require a contributing measurement.

    Examples:
        >>> monthly = Composite(freq="MS", method="first", targets=["s2"])(decoded)
    """

    def __init__(
        self,
        *,
        freq: Freq,
        method: Reducer,
        dim: str = "time",
        interpolation: Interpolation | None = None,
        closed: Literal["left", "right"] | None = None,
        label: Literal["left", "right"] | None = None,
        origin: str | datetime = "start_day",
        offset: str | timedelta | None = None,
        targets: list[str] | None = None,
        mask_sources: dict[str, str] | None = None,
        exclude: list[str] | None = None,
    ) -> None:
        if targets is None:
            targets = ["image"]
        if len(targets) != len(set(targets)):
            raise ValueError(f"duplicate raster names: {targets}")
        if exclude and len(exclude) != len(set(exclude)):
            raise ValueError(f"duplicate mask names: {exclude}")
        self.mask_sources = mask_sources or {}
        self.targets = targets
        self.exclude = exclude or []
        self.freq = freq
        self.method: Reducer = method
        self.dim = dim
        self.interpolation: Interpolation | None = interpolation
        self.closed: Literal["left", "right"] | None = closed
        self.label: Literal["left", "right"] | None = label
        self.origin = origin
        self.offset = offset

    def __call__(self, rasters: NamedRasters) -> NamedRasters:
        """Reduce the targets and their associated flags over shared calendar bins."""
        dated_names = self._dated_targets(rasters)
        if not dated_names:
            return rasters

        time_indexes = [rasters[name].get_index(self.dim) for name in dated_names]
        if any(index.empty for index in time_indexes):
            result = dict(rasters)
            mask_names = [
                mask
                for mask, source in self.mask_sources.items()
                if source in dated_names
            ]
            for name in [*dated_names, *mask_names]:
                result[name] = rasters[name].isel({self.dim: slice(0, 0)})

            return result

        freq = freq_offset(self.freq)
        bin_by_date, label = self._calendar(time_indexes, freq)

        composites = {}
        shared_bins: pd.Index | None = None
        for name in dated_names:
            raster, masks, excluded = self._observations(name, rasters)
            bins = pd.DatetimeIndex(bin_by_date.loc[raster.get_index(self.dim)])
            composite = raster.assign_coords({self.dim: bins}).gs.composite(
                freq,
                self.method,
                dim=self.dim,
                interpolation=self.interpolation,
                min_count=1 if excluded and self.method == "sum" else None,
                closed=label,
                label=label,
                origin="start",
            )
            composites[name] = composite
            if masks:
                composites.update(self._reduce_masks(raster, masks, bins, freq, label))

            # Interpolation fills every bin between the first and last acquisition.
            available_bins = bins.unique()
            if self.interpolation is not None:
                available_bins = pd.date_range(bins[0], bins[-1], freq=freq)

            if shared_bins is None:
                shared_bins = available_bins
            else:
                shared_bins = cast("pd.Index", shared_bins.intersection(available_bins))

        result = dict(rasters)
        for name, composite in composites.items():
            result[name] = composite.sel({self.dim: shared_bins})

        return result

    def _dated_targets(self, rasters: NamedRasters) -> list[str]:
        """Validate mask sources and select measurements that have dates."""
        measurements: dict[str, Raster] = {}
        for name in self.targets:
            raster = rasters[name]
            if isinstance(raster, xr.Dataset):
                raster = raster[list(raster.gs.spatial_vars)]
            measurements[name] = raster

        mask_sources = self.mask_sources
        for name, source in mask_sources.items():
            if source not in measurements:
                raise ValueError(f"mask {name!r} requires target {source!r}")
            layer = rasters[name]
            if not isinstance(layer, xr.DataArray) or layer.dtype != bool:
                raise ValueError(f"mask {name!r} must be a boolean DataArray")
            scene = measurements[source]
            common_geobox({source: scene, name: layer})
            spatial_dims = scene.gs.spatial_dims
            if not same_times(layer, scene):
                raise ValueError(f"mask {name!r} dates differ from the measurements")
            expected = (
                (self.dim, *spatial_dims) if self.dim in scene.dims else spatial_dims
            )
            if layer.dims != expected:
                raise ValueError(f"mask {name!r} must have dimensions {expected}")

        if measurements.keys() & mask_sources.keys():
            raise ValueError(
                "Composite takes measurement names. Masks follow their source."
            )
        dated_names = [
            name for name, raster in measurements.items() if self.dim in raster.dims
        ]
        for mask in self.exclude:
            if mask_sources.get(mask) not in dated_names:
                raise ValueError(
                    f"exclude requires mask {mask!r} on a selected dated input"
                )
        return dated_names

    def _calendar(
        self, time_indexes: list[pd.Index], freq: str
    ) -> tuple[pd.Series, Literal["left", "right"]]:
        """Assign all sensors to one calendar before reducing individual rasters."""
        # Assign each acquisition to a bin once. A common origin alone cannot
        # align calendar intervals such as January–February across sensors.
        dates = pd.DatetimeIndex(np.concatenate(time_indexes)).unique().sort_values()
        groups = pd.Series(True, index=dates).resample(
            freq,
            closed=self.closed,
            label=self.label,
            origin=self.origin,
            offset=self.offset,
        )
        counts = groups.size()
        bin_by_date = pd.Series(np.repeat(counts.index, counts.to_numpy()), index=dates)
        label = cast('Literal["left", "right"]', groups.label)

        return bin_by_date, label

    def _observations(
        self, name: str, rasters: NamedRasters
    ) -> tuple[Raster, dict[str, xr.DataArray], bool]:
        """Sort observations together with their masks and exclude flagged pixels."""
        raster = rasters[name]
        times = raster.get_index(self.dim)
        masks: dict[str, xr.DataArray] = {}
        for mask, source in self.mask_sources.items():
            if source == name:
                masks[mask] = cast("xr.DataArray", rasters[mask])

        # Bin labels lose the order of acquisitions within each interval.
        if not times.is_monotonic_increasing:
            order = {self.dim: times.argsort(kind="stable")}
            raster = raster.isel(order)
            masks = {mask: flags.isel(order) for mask, flags in masks.items()}

        excluded = [masks[mask] for mask in self.exclude if mask in masks]
        if excluded:
            flagged = excluded[0]
            for layer in excluded[1:]:
                flagged = flagged | layer
            raster = _mask_flagged_values(raster, flagged, self.dim)

        return raster, masks, bool(excluded)

    def _reduce_masks(
        self,
        raster: Raster,
        masks: dict[str, xr.DataArray],
        bins: pd.DatetimeIndex,
        freq: str,
        label: Literal["left", "right"],
    ) -> dict[str, xr.DataArray]:
        """Use the original observations so interpolation cannot clear a flag."""
        select = self.method in ("first", "last")
        result = {}
        missing = (
            ~complete_observations(raster, self.dim)
            if select
            else _missing_mask(raster, self.dim)
        )
        for mask, flags in masks.items():
            observations = flags.where(~missing) if select else flags | missing
            grouped = observations.assign_coords({self.dim: bins}).resample(
                {self.dim: freq}, closed=label, label=label, origin="start"
            )
            reduced = getattr(grouped, self.method)() if select else grouped.all()
            result[mask] = reduced.fillna(True).astype(bool).rename(mask)

        return result


def _mask_flagged_values(raster: Raster, flagged: xr.DataArray, dim: str) -> Raster:
    """Replace flagged measurements with NaN only on the dated bands."""
    if isinstance(raster, xr.DataArray):
        return raster.where(~flagged)

    result = raster.copy(deep=False)
    for name in raster.gs.spatial_vars:
        band = raster[name]
        if dim in band.dims:
            result[name] = band.where(~flagged)
    return result


def _missing_mask(raster: Raster, dim: str) -> xr.DataArray:
    """Mark pixels where no dated band contributed a measurement."""
    if isinstance(raster, xr.DataArray):
        return raster.isnull()

    bands = [
        raster[name] for name in raster.gs.spatial_vars if dim in raster[name].dims
    ]
    missing = bands[0].isnull()
    for band in bands[1:]:
        missing = missing & band.isnull()
    return missing


def freq_offset(freq: Freq) -> str:
    """Return the pandas alias used to group and label calendar intervals."""
    try:
        return to_offset(freq).freqstr  # type: ignore[union-attr]
    except ValueError as e:
        raise ValueError(
            f"Unknown freq {freq!r}. Use a pandas offset alias such as 'D', '5D' or 'ME'."
        ) from e


def complete_observations(raster: Raster, dim: str) -> xr.DataArray:
    """Mark pixels where every dated band has a decoded value on the same date."""
    if isinstance(raster, xr.DataArray):
        bands = [raster]
    else:
        bands = [band for band in raster.data_vars.values() if dim in band.dims]

    complete = None
    for band in bands:
        present = band.notnull()
        if BAND_DIMENSION in present.dims:
            present = present.all(BAND_DIMENSION)
        complete = present if complete is None else complete & present

    if complete is None:
        raise ValueError("no measurement bands for observation selection")
    return complete
