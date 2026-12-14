"""Replace missing pixels after decoding, before model normalization."""

from geosave.typing import Raster

from .base import RasterStep


class FillMissing(RasterStep[Raster]):
    """Fill NaN pixels in selected Datasets or DataArrays with a constant.

    Args:
        value: Replacement in the current units. Decode stored fill codes first.
        targets: Raster keys to fill. By default each result replaces its target.
        output: New key for one filled result. Keeps the raster with its gaps.
    """

    def __init__(
        self, value: float, *, targets: list[str], output: str | None = None
    ) -> None:
        super().__init__(targets=targets, output=output)
        self.value = value

    def apply(self, raster: Raster) -> Raster:
        """Return the same native type and grid with missing pixels filled."""
        return raster.fillna(self.value)
