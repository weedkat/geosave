"""Biomass density and the fraction of a polygon represented by each observation."""

from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import xarray as xr
from exactextract.raster import NumPyRasterSource
from odc.geo.roi import roi_is_empty

from geosave.geodata.vector.transform.zonal_stats import SQUARE_METRES

from .area import cell_hectares, pixel_stats, polygon_hectares


@dataclass(frozen=True, slots=True)
class BiomassMeasurement:
    """Mean density in source units and the area contributing to that mean."""

    mean: float
    observed_ha: float
    polygon_ha: float

    @property
    def coverage(self) -> float:
        """Fraction of the entire polygon with valid observations."""
        return self.observed_ha / self.polygon_ha


def measure_biomass(
    density: xr.DataArray, polygon: gpd.GeoDataFrame
) -> BiomassMeasurement:
    """Measure one observation on its native grid, including fractional pixels.

    Args:
        density: Decoded, north-up biomass density mosaic for one date.
            Missing pixels are NaN. Only the polygon's bounding window is
            loaded into memory.
        polygon: One polygon or multipolygon in any declared CRS.

    Returns:
        Mean over observed hectares, or NaN for a gap. Polygon hectares
        include areas outside the mosaic. Areas use planar metres on a local
        projected grid and spherical cell areas on a geographic grid.
    """
    if len(polygon) != 1 or polygon.geom_type.iloc[0] not in (
        "Polygon",
        "MultiPolygon",
    ):
        raise ValueError("Select one polygon to measure biomass.")

    grid = density.gs.geobox
    region = polygon.to_crs(grid.crs.wkt).gs.footprint
    extent = grid.enclosing(region)

    polygon_ha = polygon_hectares(region, extent)

    roi = grid.overlap_roi(extent)
    if roi_is_empty(roi):
        return BiomassMeasurement(np.nan, 0.0, polygon_ha)

    window = grid[roi]
    values = density[roi].to_numpy()

    if grid.crs.geographic:
        areas = np.where(np.isfinite(values), cell_hectares(window), np.nan)
        valid = NumPyRasterSource(areas, name="valid")
        weighted = NumPyRasterSource(areas * values, name="weighted")
        totals = pixel_stats(region, window, [valid, weighted], ["sum"])
        observed_ha = totals["valid_sum"]
        mean = totals["weighted_sum"] / observed_ha if observed_ha else np.nan
    else:
        source = NumPyRasterSource(values)
        stats = pixel_stats(region, window, source, ["mean", "count"])
        observed_ha = (
            stats["count"] * abs(grid.transform.determinant) / SQUARE_METRES["ha"]
        )
        mean = stats["mean"]

    # Fractional cell weights can round slightly above the polygon's area.
    return BiomassMeasurement(mean, min(observed_ha, polygon_ha), polygon_ha)
