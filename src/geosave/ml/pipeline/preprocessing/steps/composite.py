"""Reduce each selected raster's observations into calendar bins."""

from datetime import datetime, timedelta
from typing import Literal, cast

import numpy as np
import pandas as pd
import xarray as xr

from geosave.geodata.raster.transform.temporal import (
    Interpolation,
    Reducer,
    complete_observations,
)
from geosave.geodata.raster.utils.rasters import time_coordinates
from geosave.geodata.utils.datetime import Freq, freq_offset
from geosave.typing import NamedRasters, Raster

from .base import Step
from .masks import check_layer


class Composite(Step):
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
        targets: Names of the measurements to composite.
        mask_sources: Boolean raster keys and the measurements they follow.
            For example, {"clouds": "s2"} reduces clouds on the same dates as s2.
        exclude: Mask names requested on the selected inputs. Skip a pixel
            when any listed mask for its source is True. By default all
            measurements participate. For statistical reducers, each output
            mask flags bins with no unflagged measurement left. A pixel with
            no observation stays flagged even if interpolation fills it.
            With exclusions, even sums require a contributing measurement.

    Examples:
        >>> monthly = Composite("MS", "first", targets=["s2"])(decoded)
    """

    def __init__(
        self,
        freq: Freq,
        method: Reducer,
        *,
        dim: str = "time",
        interpolation: Interpolation | None = None,
        closed: Literal["left", "right"] | None = None,
        label: Literal["left", "right"] | None = None,
        origin: str | datetime = "start_day",
        offset: str | timedelta | None = None,
        targets: list[str],
        mask_sources: dict[str, str] | None = None,
        exclude: list[str] | None = None,
    ) -> None:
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
        mask_sources = self.mask_sources
        for name, source in mask_sources.items():
            if source not in self.targets:
                raise ValueError(f"mask {name!r} requires target {source!r}")
            layer = rasters[name]
            if not isinstance(layer, xr.DataArray) or layer.dtype != bool:
                raise ValueError(f"mask {name!r} must be a boolean DataArray")
            check_layer(rasters[source], layer, name)
        targets = self.targets
        if set(targets).intersection(mask_sources):
            raise ValueError(
                "Composite takes measurement names. Masks follow their source."
            )
        dated_names = [name for name in targets if self.dim in rasters[name].dims]
        for mask in self.exclude:
            if mask_sources.get(mask) not in dated_names:
                raise ValueError(
                    f"exclude requires mask {mask!r} on a selected dated input"
                )
        if not dated_names:
            return rasters

        time_indexes = [rasters[name].get_index(self.dim) for name in dated_names]
        if any(index.empty for index in time_indexes):
            result = dict(rasters)
            mask_names = [
                mask for mask, source in mask_sources.items() if source in dated_names
            ]
            for name in [*dated_names, *mask_names]:
                result[name] = rasters[name].isel({self.dim: slice(0, 0)})

            return result

        # Assign each acquisition to a bin once. A common origin alone cannot
        # align calendar intervals such as January–February across sensors.
        dates = pd.DatetimeIndex(np.concatenate(time_indexes)).unique().sort_values()
        freq = freq_offset(self.freq)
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

        select = self.method in ("first", "last")
        composites = {}
        shared_bins: pd.Index | None = None
        for name in dated_names:
            raster = rasters[name]
            times = raster.get_index(self.dim)
            masks: dict[str, xr.DataArray] = {}
            for mask, source in mask_sources.items():
                if source == name:
                    masks[mask] = cast("xr.DataArray", rasters[mask])

            # Bin labels lose the order of acquisitions within each interval.
            if not times.is_monotonic_increasing:
                order = {self.dim: times.argsort(kind="stable")}
                raster = raster.isel(order)
                masks = {mask: flags.isel(order) for mask, flags in masks.items()}
                times = raster.get_index(self.dim)

            excluded = [masks[mask] for mask in self.exclude if mask in masks]
            if excluded:
                flagged = excluded[0]
                for layer in excluded[1:]:
                    flagged = flagged | layer
                raster = _exclude_pixels(raster, flagged, self.dim)

            # Each observation now sits on its bin label, so include that
            # edge when reducing both the measurements and their masks.
            bins = pd.DatetimeIndex(bin_by_date.loc[times])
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
                timeline = time_coordinates(composite)

                # Check original dates so interpolation never creates evidence
                # for an unflagged measurement.
                missing = (
                    ~complete_observations(raster, dim=self.dim)
                    if select
                    else _missing_pixels(raster, self.dim)
                )
                for mask, flags in masks.items():
                    observations = flags.where(~missing) if select else flags | missing
                    grouped = observations.assign_coords({self.dim: bins}).resample(
                        {self.dim: freq}, closed=label, label=label, origin="start"
                    )
                    reduced = (
                        getattr(grouped, self.method)() if select else grouped.all()
                    )
                    composites[mask] = (
                        reduced.fillna(True)
                        .astype(bool)
                        .rename(mask)
                        .assign_coords(timeline.coords)
                    )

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


def _exclude_pixels(raster: Raster, flagged: xr.DataArray, dim: str) -> Raster:
    """Replace flagged measurements with NaN only on the dated bands."""
    if isinstance(raster, xr.DataArray):
        return raster.where(~flagged)

    result = raster.copy(deep=False)
    for name, band in raster.data_vars.items():
        if dim in band.dims:
            result[name] = band.where(~flagged)
    return result


def _missing_pixels(raster: Raster, dim: str) -> xr.DataArray:
    """Mark pixels where no dated band contributed a measurement."""
    if isinstance(raster, xr.DataArray):
        return raster.isnull()

    bands = [band for band in raster.data_vars.values() if dim in band.dims]
    missing = bands[0].isnull()
    for band in bands[1:]:
        missing = missing & band.isnull()
    return missing
