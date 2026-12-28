"""Read the coordinates of a bounding box in degrees.

parse_bbox((106.8, -6.2, 106.9, -6.1))   west, south, east, north around Jakarta
"""

from odc.geo.geom import BoundingBox


def parse_bbox(bbox: tuple[float, float, float, float] | BoundingBox) -> BoundingBox:
    """Read bounds in degrees as people write them.

    ODC accepts swapped latitude and longitude without an error.

    Args:
        bbox: `(west, south, east, north)` in WGS84 degrees. West exceeds east
            where the box crosses the antimeridian.

    Returns:
        The bounds with their CRS, EPSG:4326.

    Raises:
        ValueError: A coordinate cannot be in degrees, or south exceeds north.

    Examples:
        >>> parse_bbox((106.8, -6.2, 106.9, -6.1))
        BoundingBox(left=106.8, bottom=-6.2, right=106.9, top=-6.1, crs=CRS('EPSG:4326'))
    """
    west, south, east, north = bbox
    if not (
        -180 <= west <= 180 and -180 <= east <= 180 and -90 <= south <= north <= 90
    ):
        raise ValueError(
            f"The bounds {(west, south, east, north)} are not (west, south, east, "
            "north) in degrees. Longitude comes before latitude."
        )

    return BoundingBox(west, south, east, north, crs="EPSG:4326")
