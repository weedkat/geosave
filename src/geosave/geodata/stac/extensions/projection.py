"""Projection extension: the grid a file's pixels sit on."""

from __future__ import annotations

from typing import cast

import pystac
from odc.geo import CRS
from odc.geo.geobox import GeoBox
from pystac.extensions.projection import ProjectionExtension


def write_asset(asset: pystac.Asset, grid: GeoBox) -> None:
    """Write a georeferenced grid and declare Projection on the owning Item."""
    crs = cast(CRS, grid.crs)
    epsg = crs.epsg
    extension = ProjectionExtension.ext(asset, add_if_missing=True)
    extension.shape = list(grid.shape)
    extension.transform = list(grid.transform)[:6]
    extension.code = f"EPSG:{epsg}" if epsg is not None else None
    extension.wkt2 = crs.to_wkt() if epsg is None else None
