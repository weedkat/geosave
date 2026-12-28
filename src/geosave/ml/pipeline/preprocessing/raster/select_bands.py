"""Select variables or band labels in model order."""

import xarray as xr

from geosave.typing import NamedRasters

from .base import RasterStep


class SelectBand(RasterStep):
    """Extract one named band as a DataArray while keeping the original Dataset.

    Args:
        source: Dataset key supplying the observation grid and dates.
        band: Variable to select.
        output: Unused key for the selected DataArray.
    """

    def __init__(self, *, source: str, band: str, output: str) -> None:
        self.source = source
        self.band = band
        self.output = output

    def __call__(self, rasters: NamedRasters) -> NamedRasters:
        """Select a variable without reading or copying its pixels."""
        scene = rasters[self.source]
        if self.output in rasters:
            raise ValueError(f"SelectBand output {self.output!r} already exists")
        if not isinstance(scene, xr.Dataset):
            raise TypeError(f"{self.source!r} must be a Dataset")
        return {**rasters, self.output: scene[self.band]}


class SelectBands(RasterStep):
    """Select ordered Dataset variables or labels of a DataArray's band axis.

    Args:
        bands: Unique names of the bands to retain, in output order.
        targets: Raster keys to select bands from. Defaults to `["image"]`.
        output: New key for a selection from one target. Keeps the original
            raster, including bands outside the selection.

    Examples:
        Keep the full scene for a later step that needs its quality band.

        >>> rgb = SelectBands(bands=["B04", "B03", "B02"], targets=["s2"], output="rgb")
    """

    def __init__(
        self,
        *,
        bands: list[str],
        targets: list[str] | None = None,
        output: str | None = None,
    ) -> None:
        self.targets = ["image"] if targets is None else targets
        if len(set(self.targets)) != len(self.targets):
            raise ValueError(f"duplicate targets: {self.targets}")
        if output is not None and len(self.targets) != 1:
            raise ValueError("a named output requires exactly one target")
        self.output = output
        if not bands or len(bands) != len(set(bands)):
            raise ValueError("bands must contain one or more unique names")
        self.bands = bands

    def __call__(self, rasters: NamedRasters) -> NamedRasters:
        if self.output is not None and self.output in rasters:
            raise ValueError(f"output {self.output!r} already exists")

        result = dict(rasters)
        for name in self.targets:
            key = name if self.output is None else self.output
            raster = rasters[name]
            if isinstance(raster, xr.Dataset):
                result[key] = raster[self.bands]
            else:
                if "band" not in raster.indexes:
                    raise ValueError(
                        "SelectBands requires a DataArray with labelled band coordinates"
                    )
                result[key] = raster.sel(band=self.bands)
        return result
