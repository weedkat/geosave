"""Projection extension: the grid a file's pixels sit on."""

from __future__ import annotations

from typing import Required, TypedDict

import pystac
from odc.geo.geobox import GeoBox
from pystac.extensions.projection import ProjectionExtension


ProjectionFields = TypedDict(
    "ProjectionFields",
    {
        "proj:shape": Required[list[int]],
        "proj:transform": Required[list[float]],
        "proj:code": str,
        "proj:wkt2": str,
    },
    total=False,
)


def build_fields(grid: GeoBox | None) -> ProjectionFields:
    """Spell a grid as the Projection fields an asset carries.

    Args:
        grid: The grid of a file's pixels.

    Returns:
        `proj:code`, or `proj:wkt2` for a CRS without an EPSG code, with
        `proj:shape` and `proj:transform`.

    Raises:
        ValueError: The grid is missing or has no CRS.

    Examples:
        >>> build_fields(scene.gs.geobox)["proj:code"]
        'EPSG:32633'
    """
    if not isinstance(grid, GeoBox) or grid.crs is None:
        raise ValueError(
            "the raster carries no locatable grid, which a STAC asset states; "
            "keep it in an ordinary reference table instead"
        )

    epsg = grid.crs.epsg
    stated: ProjectionFields = {
        "proj:shape": list(grid.shape),
        "proj:transform": list(grid.transform)[:6],
    }

    if epsg is None:
        stated["proj:wkt2"] = grid.crs.to_wkt()
    else:
        stated["proj:code"] = f"EPSG:{epsg}"
    return stated


def write_asset(asset: pystac.Asset, grid: GeoBox) -> None:
    """Write the file grid and declare Projection on the Asset's owner."""
    fields = build_fields(grid)
    extension = ProjectionExtension.ext(asset, add_if_missing=True)
    extension.shape = fields["proj:shape"]
    extension.transform = fields["proj:transform"]
    extension.code = fields.get("proj:code")
    extension.wkt2 = fields.get("proj:wkt2")
