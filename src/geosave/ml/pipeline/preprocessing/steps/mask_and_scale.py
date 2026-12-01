"""Decode each selected leaf's CF values."""

import xarray as xr

from .base import LeafStep


class MaskAndScale(LeafStep):
    """Decode CF values with `Dataset.gs.mask_and_scale`.

    Args:
        nodes: Names of the leaves to decode; None decodes every leaf.

    Examples:
        >>> decoded = MaskAndScale()(raster_tree)
    """

    def apply(self, raster: xr.Dataset) -> xr.Dataset:
        """Return the raster with its packing and fill decoded."""
        return raster.gs.mask_and_scale()
