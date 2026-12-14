"""Read the transform, EPSG code and centroid of a raster's grid."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from geosave.typing import RasterLike
from geosave.geodata.raster.utils.rasters import get_shared_grid

from .typing import Centroid, EPSGCode, Transform

if TYPE_CHECKING:
    from odc.geo.geobox import GeoBox


def _read_geobox(
    raster: RasterLike,
) -> GeoBox:
    """Return the raster's georeferenced grid.

    Raises:
        ValueError: The raster has no grid or its grid has no CRS.
    """
    geobox = get_shared_grid(raster)
    if geobox.crs is None:
        raise ValueError("grid context needs a georeferenced grid")
    return geobox


def read_transform(
    raster: RasterLike,
) -> Transform[np.ndarray]:
    """Return the six float64 affine coefficients, `(a, b, c, d, e, f)`.

    float64 keeps sub-metre placement at UTM northings, so the transform is
    never cast with the pixels.
    """
    return np.array(_read_geobox(raster).transform[:6], dtype="float64")


def read_epsg_code(
    raster: RasterLike,
) -> EPSGCode[np.ndarray]:
    """Return the grid's int64 EPSG code, a scalar.

    Raises:
        ValueError: The CRS has no EPSG code.
    """
    crs = _read_geobox(raster).crs
    if crs is None or crs.epsg is None:
        raise ValueError(f"{crs} has no EPSG code. Reproject to a CRS with one first.")

    return np.array(crs.epsg, dtype="int64")


def read_centroid(
    raster: RasterLike,
) -> Centroid[np.ndarray]:
    """Return float32 latitude and longitude of the grid's centre, in degrees."""
    centre = _read_geobox(raster).extent.centroid.to_crs("EPSG:4326")
    longitude, latitude = centre.coords[0]
    return np.array([latitude, longitude], dtype="float32")
