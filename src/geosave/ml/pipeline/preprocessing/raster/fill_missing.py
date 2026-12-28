"""Replace missing pixels after decoding, before model normalization."""

import xarray as xr

from geosave.typing import NamedRasters

from .base import RasterStep


class FillMissing(RasterStep):
    """Fill NaN pixels in selected Datasets or DataArrays with a constant.

    Args:
        value: Replacement in the current units. Decode stored fill codes first.
        targets: Raster keys to fill. Defaults to `["image"]`.
        output: New key for one filled result. Keeps the raster with its gaps.
    """

    def __init__(
        self,
        *,
        value: float,
        targets: list[str] | None = None,
        output: str | None = None,
    ) -> None:
        self.targets = ["image"] if targets is None else targets
        if len(set(self.targets)) != len(self.targets):
            raise ValueError(f"duplicate targets: {self.targets}")
        if output is not None and len(self.targets) != 1:
            raise ValueError("a named output requires exactly one target")
        self.output = output
        self.value = value

    def __call__(self, rasters: NamedRasters) -> NamedRasters:
        if self.output is not None and self.output in rasters:
            raise ValueError(f"output {self.output!r} already exists")

        result = dict(rasters)
        for name in self.targets:
            key = name if self.output is None else self.output
            raster = rasters[name]
            if isinstance(raster, xr.Dataset):
                bands = raster[list(raster.gs.spatial_vars)]
                result[key] = raster.assign(bands.fillna(self.value))
            else:
                result[key] = raster.fillna(self.value)
        return result
