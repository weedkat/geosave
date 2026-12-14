"""Options of chipping and temporal sampling, as the stages that use them take them."""

from dataclasses import dataclass
from typing import Literal

from geosave.geodata.raster.transform.extent import Padding
from geosave.geodata.utils.datetime import Freq

from .merger import MergeWindow


@dataclass
class Chipping:
    """How rasters are cut into chips and chip outputs merged back.

    Args:
        size: Chip side in pixels: the model's input size.
        overlap: Pixels neighbouring chips share, or a fraction of `size`.
        mode: How chips reaching past a raster are padded: "reflect", "edge", "wrap" or "constant".
        constant_value: Fill of "constant" padding.
        window: Merge window over overlapping chips, such as "hann".

    Examples:
        >>> Chipping(224, overlap=0.25, window="hann")
    """

    size: int
    overlap: int | float = 0
    mode: Padding = "reflect"
    constant_value: int | float = 0
    window: MergeWindow = "boxcar"


@dataclass
class Sampling:
    """How dated rasters are cut into temporal samples, as `iter_samples` takes it.

    Args:
        freq: Temporal bucket, a pandas offset alias such as "D" or "MS".
        size: Buckets per temporal sample.
        stride: Buckets between the starts of temporal samples.
        keep: Observation a bucket keeps when several fall in it.
        missing: "skip" or "raise" when a dated raster lacks an observation
            in one of the sample's buckets.

    Examples:
        >>> Sampling("MS", size=3)
    """

    freq: Freq = "D"
    size: int = 1
    stride: int = 1
    keep: Literal["first", "last"] = "last"
    missing: Literal["skip", "raise"] = "skip"
