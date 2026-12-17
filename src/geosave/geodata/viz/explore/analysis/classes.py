"""Hectares mapped to each mutually exclusive class on a native raster grid."""

from __future__ import annotations

import numpy as np
import xarray as xr
from exactextract.raster import NumPyRasterSource
from odc.geo.geom import Geometry
from odc.geo.roi import roi_is_empty

from geosave.geodata.vector.transform.zonal_stats import SQUARE_METRES

from .area import cell_hectares, pixel_stats


def class_areas(
    class_ids: xr.DataArray, region: Geometry, class_map: dict[int, str]
) -> dict[int, float]:
    """Measure the hectares of each observed class inside a region in grid CRS.

    A missing class has zero area when other classes were observed. An empty
    result means there was no coverage. Pixels outside the legend are
    transparent on the map and excluded from the observed area here too.
    """
    grid = class_ids.gs.geobox
    roi = grid.overlap_roi(grid.enclosing(region))
    if roi_is_empty(roi):
        return {}

    window = grid[roi]
    values = class_ids[roi].to_numpy()
    valid = np.isin(values, list(class_map))
    if not valid.any():
        return {}
    source = NumPyRasterSource(np.where(valid, values, np.nan))
    if grid.crs.geographic:
        areas = np.where(valid, cell_hectares(window), np.nan)
        weights = NumPyRasterSource(areas)
        stats = pixel_stats(
            region, window, source, ["unique", "weighted_frac"], weights=weights
        )
        shares = stats["weighted_frac"]
        hectares = pixel_stats(region, window, weights, ["sum"])["sum"]
    else:
        stats = pixel_stats(region, window, source, ["unique", "frac", "count"])
        shares = stats["frac"]
        hectares = (
            stats["count"] * abs(grid.transform.determinant) / SQUARE_METRES["ha"]
        )

    # exactextract's class order can change between observations.
    return {
        int(code): float(share * hectares)
        for code, share in zip(stats["unique"], shares, strict=True)
    }
