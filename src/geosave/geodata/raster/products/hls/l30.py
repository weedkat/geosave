"""NASA HLS v2.0 Landsat 8 and 9 observations on Planetary Computer."""

from dataclasses import dataclass
from typing import Literal

from odc.stac import RasterBandMetadata

from geosave.geodata.stac.search.api import StacClient

from ..stac import Provider, StacProduct
from .bands import ANCILLARY_ASSETS, REFLECTANCE

REFLECTANCE_BANDS = (
    "B01", "B02", "B03", "B04",
    "B05", "B06", "B07", "B09",
)  # fmt: skip
BRIGHTNESS_TEMPERATURE = RasterBandMetadata(
    data_type="int16",
    nodata=-9999,
    units="degree_Celsius",
    attrs={"scale_factor": 0.01, "units": "degree_Celsius"},
)
ASSETS = {
    **dict.fromkeys(REFLECTANCE_BANDS, REFLECTANCE),
    "B10": BRIGHTNESS_TEMPERATURE,
    "B11": BRIGHTNESS_TEMPERATURE,
    **ANCILLARY_ASSETS,
}

PROVIDERS: dict[str, Provider] = {
    "planetary_computer": Provider(
        open_client=StacClient.planetary_computer,
        collection="hls2-l30",
        stac_cfg={"assets": ASSETS},
    )
}


@dataclass(kw_only=True)
class HLSL30(StacProduct):
    """HLS L30 reflectance, brightness temperatures and per-pixel quality.

    Select bands by NASA asset name. B05 is near infrared, B06 and B07 are
    shortwave infrared, and B10 and B11 are thermal. Request `Fmask` to keep
    the packed quality flags. The default pixel size is 30 m. Resampling defaults
    to bilinear for measurements and nearest for Fmask.
    """

    name = "HLS L30"
    available_bands = tuple(ASSETS)
    default_resampling = {"*": "bilinear", "Fmask": "nearest"}

    provider: Literal["planetary_computer"] = "planetary_computer"
    resolution: float | None = 30.0

    @property
    def provider_config(self) -> Provider:
        """Return the catalog declaration for this product."""
        return PROVIDERS[self.provider]
