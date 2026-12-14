"""Select variables or band labels in model order."""

import xarray as xr

from geosave.typing import Raster

from .base import RasterStep


class SelectBands(RasterStep[Raster]):
    """Select ordered Dataset variables or labels of a DataArray's band axis.

    Args:
        bands: Unique names of the bands to retain, in output order.
        targets: Raster keys to select bands from. By default each result
            replaces its target in the returned mapping.
        output: New key for a selection from one target. Keeps the original
            raster, including bands outside the selection.

    Examples:
        Keep the full scene for a later step that needs its quality band.

        >>> rgb = SelectBands(["B04", "B03", "B02"], targets=["s2"], output="rgb")
    """

    def __init__(
        self, bands: list[str], *, targets: list[str], output: str | None = None
    ) -> None:
        super().__init__(targets=targets, output=output)
        if not bands or len(bands) != len(set(bands)):
            raise ValueError("bands must contain one or more unique names")
        self.bands = bands

    def apply(self, raster: Raster) -> Raster:
        """Return the same native type with the requested bands on its grid."""
        if isinstance(raster, xr.Dataset):
            return raster[self.bands]
        if "band" not in raster.indexes:
            raise ValueError(
                "SelectBands requires a DataArray with labelled band coordinates"
            )
        return raster.sel(band=self.bands)
