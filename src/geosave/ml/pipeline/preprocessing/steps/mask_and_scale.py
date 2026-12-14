"""Decode packed measurements after acquisition."""

from geosave.typing import Raster

from .base import RasterStep


class MaskAndScale(RasterStep[Raster]):
    """Decode CF nodata, scale and offset lazily on each target.

    Args:
        targets: Raster keys to decode. By default each result replaces its target.
        output: New key for one decoded result. Keeps the stored measurements.
    """

    def apply(self, raster: Raster) -> Raster:
        """Return decoded measurements on the same grid."""
        return raster.gs.mask_and_scale()
