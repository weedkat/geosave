"""NASA HLS v2.0 Sentinel-2 observations on Planetary Computer."""

from collections.abc import Sequence
from dataclasses import dataclass

import pystac
import xarray as xr
from odc.stac import ConversionConfig

from geosave.geodata.products.stac.stamps import Stamp
from geosave.geodata.stac.search.api import StacClient

from ..base import StacProduct, StacProvider
from .metadata import ANGLE_BANDS, ASSETS, stamp_angles, stamp_fmask

REFLECTANCE_BANDS = (
    "B01", "B02", "B03", "B04", "B05", "B06",
    "B07", "B08", "B8A", "B09", "B10", "B11", "B12",
)  # fmt: skip

PLANETARY_COMPUTER = StacProvider(
    open_client=StacClient.planetary_computer,
    collection="hls2-s30",
    stac_cfg={"assets": ASSETS},
)


@dataclass(kw_only=True)
class HLSS30(StacProduct):
    """HLS S30 Sentinel-2 reflectance and per-pixel quality.

    Select bands by NASA asset name. B8A is narrow near infrared and B11
    and B12 are shortwave infrared. Request `Fmask` to keep the packed
    quality flags. The default pixel size is 30 m. Resampling defaults
    to bilinear for measurements and nearest for Fmask.
    """

    name = "HLS S30"
    description = "Harmonized Sentinel-2 reflectance"
    available_bands = (*REFLECTANCE_BANDS, *ANGLE_BANDS, "Fmask")
    default_resampling = {"*": "bilinear", "Fmask": "nearest"}

    resolution: float | None = 30.0

    @property
    def provider_config(self) -> StacProvider:
        """Planetary Computer S30 collection."""
        return PLANETARY_COMPUTER

    @property
    def stamps(self) -> tuple[str | Stamp, ...]:
        """Attach S30 measurement metadata and quality flags to each grid."""
        return ("eo", "properties", stamp_packing, stamp_angles, stamp_fmask)


def stamp_packing(
    scene: xr.Dataset,
    items: Sequence[pystac.Item],
    stac_cfg: ConversionConfig | None,
) -> xr.Dataset:
    """Attach the Sentinel-2 reflectance scale, including the B10 cirrus band."""
    stamped = {}
    for name, band in scene.data_vars.items():
        if name in REFLECTANCE_BANDS:
            stamped[name] = band.assign_attrs(scale_factor=1e-4, units="1")

    return scene.assign(stamped)
