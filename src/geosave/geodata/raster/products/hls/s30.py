"""NASA HLS v2.0 Sentinel-2 observations on Planetary Computer."""

from dataclasses import dataclass
from typing import Literal

from geosave.geodata.stac.search.api import StacClient

from ..stac import Provider, StacProduct
from .bands import ANCILLARY_ASSETS, REFLECTANCE

REFLECTANCE_BANDS = (
    "B01", "B02", "B03", "B04", "B05", "B06",
    "B07", "B08", "B8A", "B09", "B10", "B11", "B12",
)  # fmt: skip
ASSETS = {
    **dict.fromkeys(REFLECTANCE_BANDS, REFLECTANCE),
    **ANCILLARY_ASSETS,
}

PROVIDERS: dict[str, Provider] = {
    "planetary_computer": Provider(
        open_client=StacClient.planetary_computer,
        collection="hls2-s30",
        stac_cfg={"assets": ASSETS},
    )
}


@dataclass(kw_only=True)
class HLSS30(StacProduct):
    """HLS S30 Sentinel-2 reflectance and per-pixel quality.

    Select bands by NASA asset name. B8A is narrow near infrared and B11
    and B12 are shortwave infrared. Request `Fmask` to keep the packed
    quality flags. The default pixel size is 30 m. Resampling defaults
    to bilinear for measurements and nearest for Fmask.
    """

    name = "HLS S30"
    available_bands = tuple(ASSETS)
    default_resampling = {"*": "bilinear", "Fmask": "nearest"}

    provider: Literal["planetary_computer"] = "planetary_computer"
    resolution: float | None = 30.0

    @property
    def provider_config(self) -> Provider:
        """Return the catalog declaration for this product."""
        return PROVIDERS[self.provider]
