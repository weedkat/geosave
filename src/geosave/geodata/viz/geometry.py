"""Group vector features in drawing order for static plots and Explorer."""

from __future__ import annotations

from typing import cast

import geopandas as gpd

# Geometry types drawn, in drawing order: areas under lines under points.
GEOMETRY_TYPES = ("Polygon", "LineString", "Point")


def split_by_geometry_type(frame: gpd.GeoDataFrame) -> dict[str, gpd.GeoDataFrame]:
    """Group single and multipart geometries of the same kind together.

    Rows without geometry are left out.

    Returns:
        {"Polygon" | "LineString" | "Point": rows of that type, index kept},
        in drawing order, only the types the frame holds.

    Raises:
        ValueError: The frame holds no geometry, or a GeometryCollection.
    """
    has_geometry = ~(frame.geometry.is_empty | frame.geometry.isna())
    drawn = cast("gpd.GeoDataFrame", frame[has_geometry])
    if drawn.empty:
        raise ValueError("nothing to draw: the frame holds no geometry")

    geometry_types = drawn.geom_type.str.removeprefix("Multi")
    if unsupported_types := set(geometry_types) - set(GEOMETRY_TYPES):
        raise ValueError(f"cannot draw {sorted(unsupported_types)}; explode them first")

    rows_by_type = {}
    for geometry_type in GEOMETRY_TYPES:
        is_type = geometry_types == geometry_type
        if is_type.any():
            rows_by_type[geometry_type] = cast("gpd.GeoDataFrame", drawn[is_type])

    return rows_by_type
