"""Decode packed measurements after acquisition."""

from geosave.typing import NamedRasters

from .base import RasterStep


class MaskAndScale(RasterStep):
    """Decode CF nodata, scale and offset lazily on each target.

    Args:
        targets: Raster keys to decode. Defaults to `["image"]`.
        output: New key for one decoded result. Keeps the stored measurements.
    """

    def __init__(
        self, *, targets: list[str] | None = None, output: str | None = None
    ) -> None:
        self.targets = ["image"] if targets is None else targets
        if len(set(self.targets)) != len(self.targets):
            raise ValueError(f"duplicate targets: {self.targets}")
        if output is not None and len(self.targets) != 1:
            raise ValueError("a named output requires exactly one target")
        self.output = output

    def __call__(self, rasters: NamedRasters) -> NamedRasters:
        if self.output is not None and self.output in rasters:
            raise ValueError(f"output {self.output!r} already exists")

        result = dict(rasters)
        for name in self.targets:
            key = name if self.output is None else self.output
            result[key] = rasters[name].gs.mask_and_scale()
        return result
