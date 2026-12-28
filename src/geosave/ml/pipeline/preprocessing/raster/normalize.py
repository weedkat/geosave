"""Standardize each selected raster's bands with their own statistics."""

from typing import Literal

import xarray as xr

from geosave.errors import RasterValidationError
from geosave.geodata.conventions import PACKING_KEYS
from geosave.typing import NamedRasters

from .base import RasterStep


class Normalize(RasterStep):
    """Standardize bands as a pretrained encoder expects them.

    ```text
    raw rasters ─▶ MaskAndScale ─▶ Normalize ─▶ chips ─▶ model
                DN → reflectance  (x - mean[band]) / std[band]
    ```

    Args:
        mean: One mean per spatial band in Dataset order. Use `SelectBands`
            to set the same order for every target.
        std: Positive standard deviations in the same order.
        dtype: Floating-point precision for the calculation. By default,
            use the input precision.
        targets: Raster keys to normalize. Defaults to `["image"]`.
        output: New key for one normalized result. Keeps the original measurements.

    Examples:
        >>> steps = [
        ...     SelectBands(bands=["B04", "B08"], targets=["s2"]),
        ...     Normalize(mean=[0.11, 0.26], std=[0.07, 0.10], targets=["s2"]),
        ... ]
    """

    def __init__(
        self,
        *,
        mean: list[float],
        std: list[float],
        targets: list[str] | None = None,
        output: str | None = None,
        dtype: Literal["float32", "float64"] | None = None,
    ) -> None:
        self.targets = ["image"] if targets is None else targets
        if len(set(self.targets)) != len(self.targets):
            raise ValueError(f"duplicate targets: {self.targets}")
        if output is not None and len(self.targets) != 1:
            raise ValueError("a named output requires exactly one target")
        self.output = output
        if any(value <= 0 for value in std):
            raise ValueError("standard deviations must be positive")

        self.mean = mean
        self.std = std
        self.dtype = dtype

    def __call__(self, rasters: NamedRasters) -> NamedRasters:
        if self.output is not None and self.output in rasters:
            raise ValueError(f"output {self.output!r} already exists")

        result = dict(rasters)
        for name in self.targets:
            key = name if self.output is None else self.output
            raster = rasters[name]
            if not isinstance(raster, xr.Dataset):
                raise TypeError(
                    f"Normalize on {name!r} requires Dataset, got {type(raster).__name__}"
                )

            bands = list(raster.data_vars)
            if len(self.mean) != len(bands) or len(self.std) != len(bands):
                raise ValueError(
                    f"mean and std must each have one value per band in {bands}"
                )

            if self.dtype is not None:
                raster = raster.assign(raster[bands].astype(self.dtype))

            normalized = raster.copy(deep=False)
            for band_name, mean, std in zip(bands, self.mean, self.std, strict=True):
                band = raster[band_name]
                if any(band.attrs.get(key) is not None for key in PACKING_KEYS):
                    raise RasterValidationError(
                        "The values are packed. Add MaskAndScale before Normalize.",
                        variable=band.name,
                    )

                # The old units and spectrum do not describe standardized values.
                band = ((band - mean) / std).drop_attrs(deep=False)
                normalized[band_name] = band
            result[key] = normalized
        return result
