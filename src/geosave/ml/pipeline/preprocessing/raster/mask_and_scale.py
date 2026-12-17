"""Decode packed measurements after acquisition."""

from geosave.typing import Raster

from .base import SingleRasterStep


class MaskAndScale(SingleRasterStep[Raster]):
    """Decode CF nodata, scale and offset lazily on each target.

    Args:
        targets: Raster keys to decode. Defaults to `["image"]`.
        output: New key for one decoded result. Keeps the stored measurements.
    """

    def apply(self, raster: Raster) -> Raster:
        """Return decoded measurements on the same grid."""
        return raster.gs.mask_and_scale()
