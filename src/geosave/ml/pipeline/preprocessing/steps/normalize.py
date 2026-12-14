"""Standardize each selected raster's bands with their own statistics."""

from collections.abc import Mapping
from typing import Literal

import xarray as xr

from .base import RasterStep


class Normalize(RasterStep[xr.Dataset]):
    """Standardize bands with `Dataset.gs.normalize`, as a pretrained encoder expects them.

    ```text
    raw rasters ─▶ MaskAndScale ─▶ Normalize ─▶ chips ─▶ model
                DN → reflectance  (x - mean[band]) / std[band]
    ```

    Args:
        mean: Each band's mean, by variable name.
        std: Each band's standard deviation, by variable name.
        dtype: Optional floating-point precision for the calculation. A final
            cast after normalization can yield different pixel values.
        targets: Raster keys to normalize. By default each result replaces its target.
        output: New key for one normalized result. Keeps the original measurements.

    Examples:
        >>> Preprocessor([
        ...     Normalize(mean={"B04": 0.11}, std={"B04": 0.07}, targets=["s2"]),
        ... ])

        # Under data.init_args.preprocessing_steps in a training config
        - class_path: geosave.ml.Normalize
          init_args:
            mean: {B02: 0.08, B03: 0.10, B04: 0.11, B08: 0.26}
            std: {B02: 0.05, B03: 0.05, B04: 0.07, B08: 0.10}
            targets: [s2]
    """

    accepted_types = (xr.Dataset,)

    def __init__(
        self,
        mean: Mapping[str, float],
        std: Mapping[str, float],
        *,
        targets: list[str],
        output: str | None = None,
        dtype: Literal["float32", "float64"] | None = None,
    ) -> None:
        super().__init__(targets=targets, output=output)
        if any(value <= 0 for value in std.values()):
            raise ValueError("standard deviations must be positive")

        self.mean = mean
        self.std = std
        self.dtype = dtype

    def apply(self, raster: xr.Dataset) -> xr.Dataset:
        """Return a Dataset with standardized variables on the original grid."""
        if self.dtype is not None:
            raster = raster.astype(self.dtype)

        return raster.gs.normalize(self.mean, self.std)
