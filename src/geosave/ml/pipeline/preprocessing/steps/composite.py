"""Reduce each selected leaf's observations into calendar bins."""

from datetime import datetime, timedelta
from typing import Literal

import xarray as xr

from geosave.geodata.core.raster.transform.temporal import Interpolation, Reducer
from geosave.geodata.utils.datetime import Freq

from .base import LeafStep


class Composite(LeafStep):
    """Reduce observations into calendar bins with `Dataset.gs.composite`.

    A leaf without `dim`, such as a static elevation, passes through.

    Args:
        freq: Pandas offset alias, such as "MS".
        method: Native reducer; class IDs permit only first or last.
        dim: Datetime dimension to resample.
        interpolation: Fill interior pixel gaps after reduction. None keeps gaps.
        closed: Inclusive bin edge, following native resample defaults.
        label: Bin label edge, following native resample defaults.
        origin: Native resample origin.
        offset: Shift applied to the origin.
        nodes: Names of the leaves to composite; None composites every leaf.

    Examples:
        >>> monthly = Composite("MS", "median", nodes=["s2"])(decoded)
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
        nodes: list[str] | None = None,
    ) -> None:
        super().__init__(nodes)
        self.freq = freq
        self.method: Reducer = method
        self.dim = dim
        self.interpolation: Interpolation | None = interpolation
        self.closed: Literal["left", "right"] | None = closed
        self.label: Literal["left", "right"] | None = label
        self.origin = origin
        self.offset = offset

    def apply(self, raster: xr.Dataset) -> xr.Dataset:
        """Return the raster on its calendar bins."""
        return raster.gs.composite(
            self.freq,
            self.method,
            dim=self.dim,
            interpolation=self.interpolation,
            closed=self.closed,
            label=self.label,
            origin=self.origin,
            offset=self.offset,
        )
