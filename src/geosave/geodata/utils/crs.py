"""WGS84 coordinate and bounding box validation."""

MIN_LATITUDE = -90.0
MAX_LATITUDE = 90.0
MIN_LONGITUDE = -180.0
MAX_LONGITUDE = 180.0


def validate_wgs84_bbox(bbox: tuple[float, float, float, float] | None) -> None:
    """Check WGS84 bounds and axis order.

    Args:
        bbox: `(min_longitude, min_latitude, max_longitude, max_latitude)`, or
            None.

    Raises:
        ValueError: A coordinate is outside WGS84 bounds or the minimum
            latitude exceeds the maximum.
    """
    if bbox is None:
        return
    minx, miny, maxx, maxy = bbox
    if not all(MIN_LATITUDE <= value <= MAX_LATITUDE for value in (miny, maxy)):
        raise ValueError(f"Latitude out of WGS84 range: {miny}, {maxy}")
    if not all(MIN_LONGITUDE <= value <= MAX_LONGITUDE for value in (minx, maxx)):
        raise ValueError(f"Longitude out of WGS84 range: {minx}, {maxx}")
    if miny > maxy:
        raise ValueError(
            f"Latitude miny ({miny}) cannot be greater than maxy ({maxy})."
        )


def validate_wgs84_coordinate(
    latitude: float,
    longitude: float,
) -> tuple[float, float]:
    """Validate a WGS84 coordinate, wrapping longitude into [-180, 180).

    Latitude has no analogous wrap (no meaningful fix past a pole) — still raises.

    Args:
        latitude: Latitude in WGS84 degrees.
        longitude: Longitude in WGS84 degrees.

    Returns:
        Latitude and wrapped longitude.

    Raises:
        ValueError: Latitude is outside [-90, 90].
    """
    if not MIN_LATITUDE <= latitude <= MAX_LATITUDE:
        raise ValueError(
            f"Latitude must be between {MIN_LATITUDE} and {MAX_LATITUDE} degrees, "
            f"got {latitude}"
        )
    span = MAX_LONGITUDE - MIN_LONGITUDE
    return latitude, ((longitude - MIN_LONGITUDE) % span) + MIN_LONGITUDE
