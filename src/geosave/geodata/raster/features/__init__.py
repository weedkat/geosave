"""Per-pixel spectral indices, cloud masks and shadow masks derived from bands.

Examples:
    >>> raster = raster.assign(ndvi=features.ndvi(raster, nir="B08", red="B04"))
    >>> clear = features.scl_valid_mask(raster, scl="SCL")
"""

from geosave.geodata.raster.features.cloud_mask import (
    cdi_cloud_mask,
    cirrus_cloud_mask,
    s2cloudless_mask,
    scl_cloud_mask,
    scl_valid_mask,
)
from geosave.geodata.raster.features.cloud_shadow import shadow_mask
from geosave.geodata.raster.features.spectral_indices import (
    bsi,
    evi,
    evi2,
    mndwi,
    msavi2,
    nbr,
    ndbi,
    ndci,
    ndmi,
    ndre,
    ndsi,
    ndvi,
    ndwi,
    savi,
)

__all__ = [
    "s2cloudless_mask",
    "cdi_cloud_mask",
    "cirrus_cloud_mask",
    "scl_cloud_mask",
    "scl_valid_mask",
    "ndvi",
    "evi",
    "evi2",
    "savi",
    "msavi2",
    "ndre",
    "bsi",
    "ndbi",
    "ndwi",
    "mndwi",
    "ndci",
    "ndmi",
    "nbr",
    "ndsi",
    "shadow_mask",
]
