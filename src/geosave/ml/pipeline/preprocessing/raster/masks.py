"""Create named boolean rasters alongside the original observations."""

from abc import abstractmethod

import xarray as xr

from geosave.geodata.conventions import TIME_COORDINATE
from geosave.geodata.raster.utils.rasters import time_coordinates
from geosave.typing import NamedRasters, Raster

from .base import RasterStep


def check_layer(scene: Raster, layer: xr.DataArray, name: str) -> None:
    """Require a spatial layer on the same grid and observations."""
    dims = scene.gs.spatial_dims
    if (
        dims is None
        or layer.gs.geobox is None
        or layer.gs.geobox != scene.gs.geobox
        or layer.gs.spatial_dims != dims
    ):
        raise ValueError(f"{name!r} must share the measurement grid")
    if not time_coordinates(layer).equals(time_coordinates(scene)):
        raise ValueError(f"{name!r} dates differ from the measurements")
    expected = (TIME_COORDINATE, *dims) if TIME_COORDINATE in scene.dims else dims
    if layer.dims != expected:
        raise ValueError(f"{name!r} must have dimensions {expected}")


class _Mask(RasterStep):
    """Read one Dataset and add a new boolean raster without replacing any inputs."""

    def __init__(self, *, source: str = "image", output: str) -> None:
        self.source = source
        self.output = output
        self.in_keys = [source]
        self.out_keys = [output]

    def __call__(self, rasters: NamedRasters) -> NamedRasters:
        if self.output in rasters:
            raise ValueError(f"mask output {self.output!r} already exists")
        scene = rasters[self.source]
        if not isinstance(scene, xr.Dataset):
            raise TypeError(f"{self.source!r} must be a Dataset")
        mask = self.compute_mask(scene, rasters)
        check_layer(scene, mask, self.output)
        return {**rasters, self.output: mask.rename(self.output)}

    @abstractmethod
    def compute_mask(self, scene: xr.Dataset, rasters: NamedRasters) -> xr.DataArray:
        """Compute the condition on the source grid."""


class SCLCloudMask(_Mask):
    """Add a boolean cloud and shadow mask from Sentinel-2 L2A class IDs.

    Args:
        source: Dataset supplying the observation grid and normally SCL. Defaults to `image`.
        output: New raster name. True flags a requested class.
        scl: Scene classification variable.
        cloud_classes: SCL codes for shadow, clouds and cirrus.
        scl_source: Optional separate file key to read when the source lacks SCL.
    """

    def __init__(
        self,
        *,
        source: str = "image",
        output: str,
        scl: str = "SCL",
        cloud_classes: tuple[int, ...] = (3, 8, 9, 10),
        scl_source: str | None = None,
    ) -> None:
        super().__init__(source=source, output=output)
        self.scl = scl
        self.cloud_classes = cloud_classes
        self.scl_source = scl_source

    def source_bands(self, name: str) -> dict[str, str | None]:
        """Report the scene classification band and its optional source."""
        return {self.scl: self.scl_source}

    def compute_mask(self, scene: xr.Dataset, rasters: NamedRasters) -> xr.DataArray:
        """Read the classification for the same observations, even when stored separately."""
        from geosave.geodata.raster.features.cloud_mask import scl_cloud_mask

        if self.scl not in scene and self.scl_source is not None:
            quality = rasters[self.scl_source]
            if not isinstance(quality, xr.Dataset):
                raise TypeError(f"{self.scl_source!r} must be a Dataset")
            scene = quality
        return scl_cloud_mask(scene, scl=self.scl, cloud_classes=self.cloud_classes)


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

    def source_bands(self, name: str) -> dict[str, str | None]:
        """Report the classification band."""
        return {self.band: None}

    def compute_mask(self, scene: xr.Dataset, rasters: NamedRasters) -> xr.DataArray:
        """Select the requested class codes without carrying their legend."""
        return scene[self.band].isin(self.values).drop_attrs(deep=False)


class S2CloudlessMask(_Mask):
    """Detect clouds on decoded Sentinel-2 L1C top-of-atmosphere reflectance.

    Args:
        source: Dataset containing B01, B02, B04, B05, B08, B8A, B09, B10, B11 and B12.
            Defaults to `image`.
        output: New boolean raster key. True flags a cloud.
        probability_threshold: Detector cutoff between zero and one.
    """

    bands = ("B01", "B02", "B04", "B05", "B08", "B8A", "B09", "B10", "B11", "B12")

    def __init__(
        self, *, source: str = "image", output: str, probability_threshold: float = 0.4
    ) -> None:
        super().__init__(source=source, output=output)
        if not 0 <= probability_threshold <= 1:
            raise ValueError("probability_threshold must be between 0 and 1")
        self.probability_threshold = probability_threshold

    def source_bands(self, name: str) -> dict[str, str | None]:
        """Report the detector's required reflectance bands."""
        return dict.fromkeys(self.bands)

    def compute_mask(self, scene: xr.Dataset, rasters: NamedRasters) -> xr.DataArray:
        """Apply s2cloudless to decoded reflectance."""
        from geosave.geodata.raster.features.cloud_mask import s2cloudless_mask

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
