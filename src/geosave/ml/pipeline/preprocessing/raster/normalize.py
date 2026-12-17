"""Standardize each selected raster's bands with their own statistics."""

from typing import Literal

import xarray as xr

from .base import SingleRasterStep


class Normalize(SingleRasterStep[xr.Dataset]):
    """Standardize bands with `Dataset.gs.normalize`, as a pretrained encoder expects them.

    ```text
    raw rasters ─▶ MaskAndScale ─▶ Normalize ─▶ chips ─▶ model
                DN → reflectance  (x - mean[band]) / std[band]
    ```

    Args:
        mean: One mean per band in Dataset variable order. Use `SelectBands`
            to set the same order for every target.
        std: Positive standard deviations in the same order.
        dtype: Floating-point precision for the calculation. By default,
            use the input precision.
        targets: Raster keys to normalize. Defaults to `["image"]`.
        output: New key for one normalized result. Keeps the original measurements.

    Examples:
        >>> RasterPreprocessor([
        ...     SelectBands(["B04", "B08"], targets=["s2"]),
        ...     Normalize(mean=[0.11, 0.26], std=[0.07, 0.10], targets=["s2"]),
        ... ])
    """

    accepted_types = (xr.Dataset,)

    def __init__(
        self,
        mean: list[float],
        std: list[float],
        *,
        targets: list[str] | None = None,
        output: str | None = None,
        dtype: Literal["float32", "float64"] | None = None,
    ) -> None:
        super().__init__(targets=targets, output=output)
        if any(value <= 0 for value in std):
            raise ValueError("standard deviations must be positive")

        self.mean = mean
        self.std = std
        self.dtype = dtype

    def apply(self, raster: xr.Dataset) -> xr.Dataset:
        """Return a Dataset with standardized variables on the original grid."""
        bands = list(raster.data_vars)
        if len(self.mean) != len(bands) or len(self.std) != len(bands):
            raise ValueError(
                f"mean and std must each have one value per band in {bands}"
            )

        if self.dtype is not None:
            raster = raster.astype(self.dtype)

        mean = dict(zip(bands, self.mean, strict=True))
        std = dict(zip(bands, self.std, strict=True))
        return raster.gs.normalize(mean, std)
