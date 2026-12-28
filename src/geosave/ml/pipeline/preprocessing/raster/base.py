"""Apply ordered preprocessing steps to named rasters."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from geosave.typing import NamedRasters, Raster


class RasterStep(ABC):
    """Read named rasters and return an updated mapping.

    Preserve unrelated rasters and leave the caller's mapping intact.
    """

    @abstractmethod
    def __call__(self, rasters: NamedRasters) -> NamedRasters:
        """Return updated rasters without mutating the caller's input."""


def preprocess_rasters(
    rasters: NamedRasters, steps: Sequence[RasterStep]
) -> NamedRasters:
    """Apply the same ordered transformations used in training and prediction.

    Args:
        rasters: Observations keyed by source name.
        steps: Operations to apply in order.

    Returns:
        The complete mapping, including intermediate rasters and masks.
        Each task selects the inputs it needs before sampling.
    """
    for step in steps:
        rasters = step(rasters)
    return rasters


def same_times(first: Raster, second: Raster) -> bool:
    """Compare the `time` labels of two rasters, including scalar dates."""
    time, other = first.coords.get("time"), second.coords.get("time")
    if time is None or other is None:
        return time is other
    return time.variable.equals(other.variable)
