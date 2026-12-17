"""Keyword options for temporal grouping and spatial chipping."""

from typing import Literal, NotRequired, TypedDict

from geosave.geodata.raster.transform.extent import Padding
from geosave.geodata.utils.datetime import Freq


class TemporalOptions(TypedDict, total=False):
    """Select observations with `gs.iter_temporal`.

    Attributes:
        freq: Calendar bucket frequency, daily (`"D"`) by default.
        size: Consecutive buckets per window. Defaults to 1.
        stride: Buckets between window starts. Defaults to 1.
        keep: Retain the first or last observation per bucket. Defaults to last.
        missing: Skip incomplete windows or raise an error. Defaults to skip.
    """

    freq: Freq
    size: int
    stride: int
    keep: Literal["first", "last"]
    missing: Literal["skip", "raise"]


class ChippingOptions(TypedDict):
    """Cut spatial chips with `gs.RasterChipper`.

    Attributes:
        size: Required chip side in pixels.
        overlap: Shared pixels (integer) or fraction of the side (float).
            Defaults to 0.
        mode: Padding at the raster edge. Defaults to `"reflect"`.
        constant_value: Fill for constant padding. Defaults to 0.
    """

    size: int
    overlap: NotRequired[int | float]
    mode: NotRequired[Padding]
    constant_value: NotRequired[int | float]
