"""Create named boolean rasters alongside the original observations."""

from abc import abstractmethod

import xarray as xr

from geosave.typing import NamedRasters, Raster

from .base import RasterStep


class _Mask(RasterStep):
    """Read one raster and add a new boolean raster without replacing any inputs."""

    def __init__(self, *, source: str = "image", output: str) -> None:
        self.source = source
        self.output = output

    def __call__(self, rasters: NamedRasters) -> NamedRasters:
        scene = rasters[self.source]
        if self.output in rasters:
            raise ValueError(f"mask output {self.output!r} already exists")
        mask = self.compute_mask(scene)
        return {**rasters, self.output: mask.rename(self.output)}

    @abstractmethod
    def compute_mask(self, scene: Raster) -> xr.DataArray:
        """Compute the condition on the source grid."""


class SCLCloudMask(_Mask):
    """Flag clouds and shadows in a Sentinel-2 L2A scene classification layer.

    Args:
        source: Key of the classification DataArray selected with `SelectBand`.
        output: New key for the boolean cloud mask.
        cloud_classes: Class IDs for shadows, clouds and cirrus.
    """

    def __init__(
        self,
        *,
        source: str,
        output: str,
        cloud_classes: tuple[int, ...] = (3, 8, 9, 10),
    ) -> None:
        super().__init__(source=source, output=output)
        self.cloud_classes = cloud_classes

    def compute_mask(self, scene: Raster) -> xr.DataArray:
        """Flag the selected class IDs without carrying the class legend."""
        if not isinstance(scene, xr.DataArray):
            raise TypeError(f"{self.source!r} must be a classification DataArray")
        return scene.isin(self.cloud_classes).drop_attrs(deep=False)


class ClassMask(_Mask):
    """Flag specified class IDs, for example SCL 11 for snow or 1 for saturation.

    Args:
        source: Dataset containing the classification. Defaults to `image`.
        output: New raster key for the boolean flags.
        band: Variable containing class IDs.
        values: Codes to flag as True.
    """

    def __init__(
        self, *, source: str = "image", output: str, band: str, values: list[int]
    ) -> None:
        super().__init__(source=source, output=output)
        self.band = band
        self.values = values

    def compute_mask(self, scene: Raster) -> xr.DataArray:
        """Select the requested class codes without carrying their legend."""
        if not isinstance(scene, xr.Dataset):
            raise TypeError(f"{self.source!r} must be a Dataset")
        return scene[self.band].isin(self.values).drop_attrs(deep=False)


class S2CloudlessMask(_Mask):
    """Detect clouds on decoded Sentinel-2 L1C top-of-atmosphere reflectance.

    Args:
        source: Dataset containing B01, B02, B04, B05, B08, B8A, B09, B10, B11 and B12.
            Defaults to `image`.
        output: New boolean raster key. True flags a cloud.
        probability_threshold: Detector cutoff between zero and one.
    """

    def __init__(
        self, *, source: str = "image", output: str, probability_threshold: float = 0.4
    ) -> None:
        super().__init__(source=source, output=output)
        if not 0 <= probability_threshold <= 1:
            raise ValueError("probability_threshold must be between 0 and 1")
        self.probability_threshold = probability_threshold

    def compute_mask(self, scene: Raster) -> xr.DataArray:
        """Apply s2cloudless to decoded reflectance."""
        from geosave.geodata.raster.xarray.features.clouds import s2cloudless_mask

        if not isinstance(scene, xr.Dataset):
            raise TypeError(f"{self.source!r} must be a Dataset")
        return s2cloudless_mask(
            scene,
            b01="B01",
            b02="B02",
            b04="B04",
            b05="B05",
            b08="B08",
            b8a="B8A",
            b09="B09",
            b10="B10",
            b11="B11",
            b12="B12",
            probability_threshold=self.probability_threshold,
        )
