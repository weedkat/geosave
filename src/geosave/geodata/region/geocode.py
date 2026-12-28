"""Translate between place names and locations with OpenStreetMap's Nominatim."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import pandas as pd

from geosave.__about__ import __version__
from geosave.typing import GeoDataFrame, typed

if TYPE_CHECKING:
    from geopy.location import Location

_USER_AGENT = f"GeoSave/{__version__} (+https://github.com/weedkat/geosave)"


@dataclass(frozen=True)
class Address:
    """The names of the areas a location lies in.

    The fields follow GeocodeJSON. A level is None where OpenStreetMap has no
    name for it. Jakarta and Berlin have no state, for example.

    Attributes:
        display_name: Full address on one line, most specific part first.
        district: Part of a city, such as a borough or suburb.
        city: City, town or village.
        county: Area between the city and the state.
        state: State, province or region.
        country: Country name.
        country_code: Two-letter ISO 3166-1 code in lower case.

    Examples:
        >>> address = region.reverse_geocode()
        >>> address.display_name
        'Sungai Melayu Rayak, Ketapang, West Kalimantan, Indonesia'
        >>> address.city, address.state
        ('Ketapang', 'West Kalimantan')
    """

    display_name: str
    district: str | None = None
    city: str | None = None
    county: str | None = None
    state: str | None = None
    country: str | None = None
    country_code: str | None = None


@lru_cache(maxsize=256)
def reverse_geocode(latitude: float, longitude: float) -> Address | None:
    """Name the location at one coordinate, in English.

    Sends the coordinate to Nominatim. Results are cached per coordinate.

    Args:
        latitude: Latitude in WGS84 degrees.
        longitude: Longitude in WGS84 degrees.

    Returns:
        The address, or None where OpenStreetMap has none, as on the open sea.

    Raises:
        ValueError: Latitude is outside [-90, 90].
        geopy.exc.GeopyError: Nominatim cannot be reached or refuses the request.

    Examples:
        >>> reverse_geocode(-1.8, 110.3).city
        'Ketapang'
    """
    from geopy.geocoders import Nominatim

    # Geopy types its sentinel defaults too narrowly for these arguments.
    client: Any = Nominatim(user_agent=_USER_AGENT)
    location: Location | None = client.reverse(
        (latitude, longitude), timeout=5, language="en"
    )
    if location is None:
        return None

    # Nominatim labels one level differently by country and settlement size.
    names = location.raw["address"]
    labels_by_field = {
        "district": ("city_district", "district", "borough", "suburb"),
        "city": ("city", "town", "village", "hamlet", "municipality"),
        "county": ("county",),
        "state": ("state", "province", "region"),
        "country": ("country",),
        "country_code": ("country_code",),
    }
    levels = {}
    for field, labels in labels_by_field.items():
        found = [names[label] for label in labels if label in names]
        levels[field] = found[0] if found else None

    return Address(display_name=location.address, **levels)


def search_places(query: str, *, limit: int = 5) -> GeoDataFrame:
    """Find places by name, each with its boundary from OpenStreetMap.

    Nominatim searches OpenStreetMap and ranks its matches, best first. A
    place OpenStreetMap maps as an area (an administrative boundary, a park,
    a building) has its outline as a polygon; a place mapped only as a node,
    as many villages are, stays a point. One name often matches several
    places, sometimes with the same `display_name` (a district and the
    subdistrict it contains), so look at the rows before choosing one.

    Nominatim's usage policy allows about one request a second and forbids
    search-as-you-type, so call this on a submitted query. Results are cached
    per query.

    Args:
        query: Place name or address, such as "Menteng, Jakarta".
        limit: Most places to return, best match first.

    Returns:
        One row per place in EPSG:4326, with Nominatim's columns
        `display_name`, `class`, `type`, `osm_type` and `osm_id`. Empty when
        nothing matches.

    Raises:
        geopy.exc.GeopyError: Nominatim cannot be reached or refuses the request.

    Examples:
        >>> places = gs.search_places("Menteng, Jakarta")
        >>> places[["display_name", "osm_type"]].head(2)
                                                display_name  osm_type
        0  Menteng, Central Jakarta, Special Capital Reg...  relation
        1  Menteng, Central Jakarta, Special Capital Reg...  relation
        >>> menteng = places.iloc[0].gs.region.set_time("2019-08")
    """
    columns = ["display_name", "class", "type", "osm_type", "osm_id"]

    features = []
    for location in _request_places(query.strip(), limit):
        features.append(
            {
                "type": "Feature",
                "properties": {column: location.raw[column] for column in columns},
                "geometry": location.raw["geojson"],
            }
        )

    places = gpd.GeoDataFrame.from_features(
        features, crs="EPSG:4326", columns=pd.Index([*columns, "geometry"])
    )
    return typed(places)


@lru_cache(maxsize=64)
def _request_places(query: str, limit: int) -> tuple[Location, ...]:
    """Cache Nominatim's answer, so changing a returned table cannot alter it."""
    from geopy.geocoders import Nominatim

    # Geopy types its sentinel defaults too narrowly for these arguments.
    client: Any = Nominatim(user_agent=_USER_AGENT)
    locations = client.geocode(
        query,
        exactly_one=False,
        limit=limit,
        geometry="geojson",
        timeout=10,
        language="en",
    )
    return tuple(locations or ())
