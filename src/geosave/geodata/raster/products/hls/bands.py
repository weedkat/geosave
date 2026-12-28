"""ODC asset declarations shared by HLS v2.0 Landsat and Sentinel-2."""

import numpy as np
from odc.stac import RasterBandMetadata

# NASA HLS v2.0 User Guide, tables 6–9.
# https://lpdaac.usgs.gov/documents/1698/HLS_User_Guide_V2.pdf
# ODC copies attrs to xarray. Its units field alone stays in the asset metadata.
REFLECTANCE = RasterBandMetadata(
    data_type="int16", nodata=-9999, attrs={"scale_factor": 1e-4, "units": "1"}
)
ANGLE = RasterBandMetadata(
    data_type="uint16",
    nodata=40000,
    units="degree",
    attrs={"scale_factor": 0.01, "units": "degree"},
)

# Bit 0 is reserved. Bits 6 and 7 together encode the aerosol level.
FMASK_FLAGS = {
    "flag_masks": np.array([2, 4, 8, 16, 32, 192, 192, 192, 192], dtype="uint8"),
    "flag_values": np.array([2, 4, 8, 16, 32, 0, 64, 128, 192], dtype="uint8"),
    "flag_meanings": (
        "cloud adjacent_to_cloud_or_shadow cloud_shadow snow_or_ice water "
        "climatology_aerosol low_aerosol moderate_aerosol high_aerosol"
    ),
}

ANCILLARY_ASSETS = {
    **dict.fromkeys(("SZA", "SAA", "VZA", "VAA"), ANGLE),
    "Fmask": RasterBandMetadata(
        data_type="uint8",
        nodata=255,
        attrs=FMASK_FLAGS,
    ),
}
