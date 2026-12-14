"""NASA HLS v2.0 Landsat 8 and 9 observations on Planetary Computer."""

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
    "B01", "B02", "B03", "B04",
    "B05", "B06", "B07", "B09",
)  # fmt: skip
THERMAL_BANDS = ("B10", "B11")

PLANETARY_COMPUTER = StacProvider(
    open_client=StacClient.planetary_computer,
    collection="hls2-l30",
    stac_cfg={"assets": ASSETS},
)


@dataclass(kw_only=True)
class HLSL30(StacProduct):
    """HLS L30 reflectance, brightness temperatures and per-pixel quality.

    Select bands by NASA asset name. B05 is near infrared, B06 and B07 are
    shortwave infrared, and B10 and B11 are thermal. Request `Fmask` to keep
    the packed quality flags. The default pixel size is 30 m. Resampling defaults
    to bilinear for measurements and nearest for Fmask.
    """

    name = "HLS L30"
    description = "Harmonized Landsat reflectance and brightness temperature"
    available_bands = (*REFLECTANCE_BANDS, *THERMAL_BANDS, *ANGLE_BANDS, "Fmask")
    default_resampling = {"*": "bilinear", "Fmask": "nearest"}

    resolution: float | None = 30.0

    @property
    def provider_config(self) -> StacProvider:
        """Planetary Computer L30 collection."""
        return PLANETARY_COMPUTER

    @property
    def stamps(self) -> tuple[str | Stamp, ...]:
        """Attach L30 measurement metadata and quality flags to each grid."""
        return ("eo", "properties", stamp_packing, stamp_angles, stamp_fmask)


def stamp_packing(
    scene: xr.Dataset,
    items: Sequence[pystac.Item],
    stac_cfg: ConversionConfig | None,
) -> xr.Dataset:
    """Attach the Landsat reflectance and brightness temperature scales."""
    stamped = {}
    for name, band in scene.data_vars.items():
        if name in REFLECTANCE_BANDS:
            stamped[name] = band.assign_attrs(scale_factor=1e-4, units="1")
        elif name in THERMAL_BANDS:
            stamped[name] = band.assign_attrs(scale_factor=0.01, units="degree_Celsius")

    return scene.assign(stamped)
