"""Storage and quality metadata shared by NASA's HLS v2.0 collections."""

from collections.abc import Sequence

import pystac
import xarray as xr
from odc.stac import ConversionConfig

from geosave.geodata.raster.attrs.groups.cf import CFFlags
from geosave.geodata.raster.attrs.stamp import stamp_attrs

# NASA HLS v2.0 User Guide, tables 6–9.
# https://lpdaac.usgs.gov/documents/1698/HLS_User_Guide_V2.pdf
ANGLE_BANDS = ("SZA", "SAA", "VZA", "VAA")

# Bit 0 is reserved. Bits 6 and 7 together encode the aerosol level.
FMASK_FLAGS = CFFlags(
    flag_masks=[2, 4, 8, 16, 32, 192, 192, 192, 192],
    flag_values=[2, 4, 8, 16, 32, 0, 64, 128, 192],
    flag_meanings=(
        "cloud adjacent_to_cloud_or_shadow cloud_shadow snow_or_ice water "
        "climatology_aerosol low_aerosol moderate_aerosol high_aerosol"
    ),
)

ASSETS = {
    "*": {"data_type": "int16", "nodata": -9999},
    "Fmask": {"data_type": "uint8", "nodata": 255},
    **{name: {"data_type": "uint16", "nodata": 40000} for name in ANGLE_BANDS},
}


def stamp_angles(
    scene: xr.Dataset,
    items: Sequence[pystac.Item],
    stac_cfg: ConversionConfig | None,
) -> xr.Dataset:
    """Sun and view angles are stored in hundredths of a degree."""
    stamped = {}
    for name, band in scene.data_vars.items():
        if name in ANGLE_BANDS:
            stamped[name] = band.assign_attrs(scale_factor=0.01, units="degree")

    return scene.assign(stamped)


def stamp_fmask(
    scene: xr.Dataset,
    items: Sequence[pystac.Item],
    stac_cfg: ConversionConfig | None,
) -> xr.Dataset:
    """Label the quality bits without decoding them into separate rasters."""
    if "Fmask" not in scene.data_vars:
        return scene

    flags = FMASK_FLAGS.for_dtype(scene.Fmask.dtype)
    return scene.assign(Fmask=stamp_attrs(scene.Fmask, flags))
