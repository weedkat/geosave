"""Fractional coverage in a raster's native pixel coordinates."""

from __future__ import annotations

from typing import cast

import numpy as np
import shapely
from exactextract import exact_extract
from exactextract.raster import NumPyRasterSource
from odc.geo.geobox import GeoBox
from odc.geo.geom import Geometry

from geosave.geodata.vector.transform.zonal_stats import SQUARE_METRES


def polygon_hectares(region: Geometry, extent: GeoBox) -> float:
    """Include the whole polygon, even beyond the raster's edge."""
    assert extent.crs is not None
    if extent.crs.geographic:
        # One wide cell per latitude row measures the full polygon.
        strips = extent.zoom_to((extent.height, 1))
        source = NumPyRasterSource(cell_hectares(strips))
        return pixel_stats(region, strips, source, ["sum"])["sum"]
    if extent.crs.units == ("metre", "metre"):
        return region.area / SQUARE_METRES["ha"]
    raise ValueError("Coverage needs a grid in metres or degrees.")


def pixel_stats(
    region: Geometry,
    grid: GeoBox,
    sources: NumPyRasterSource | list[NumPyRasterSource],
    stats: list[str],
    *,
    weights: NumPyRasterSource | None = None,
) -> dict:
    """Measure on exactextract's unit grid, with y increasing north."""
    # In map coordinates a diagonal through a grid corner can skip a whole
    # cell after a CRS round trip. Integer cell edges and subpixel precision
    # remove that numerical noise without resampling the measurements.
    shape = grid.flipy().project(region)
    polygon = shapely.set_precision(shape.geom, 1e-8)
    feature = {"geometry": polygon.__geo_interface__}
    result = cast("list[dict]", exact_extract(sources, feature, stats, weights=weights))
    return result[0]["properties"]


def cell_hectares(grid: GeoBox) -> np.ndarray:
    """Spherical cell area by latitude row, using the CRS's equatorial radius."""
    north = grid.boundingbox.top
    edges = north + np.arange(grid.height + 1) * grid.resolution.y
    latitude = np.deg2rad(edges)
    width = np.deg2rad(grid.resolution.x)
    assert grid.crs is not None and grid.crs.proj.ellipsoid is not None
    radius = grid.crs.proj.ellipsoid.semi_major_metre
    areas = -np.diff(np.sin(latitude)) * width * radius**2
    return areas[:, None] / SQUARE_METRES["ha"]
