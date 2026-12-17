"""Place search and reverse geocoding backed by OpenStreetMap Nominatim."""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from geopy.location import Location

from geosave.__about__ import __version__
from geosave.geodata.utils.crs import validate_wgs84_coordinate
from geosave.typing import GeoDataFrame, typed

_USER_AGENT = f"GeoSave/{__version__} (+https://github.com/weedkat/geosave)"

_ADMIN_SUFFIXES = re.compile(
    r"\s+(Province|State|Region|District|Prefecture|Department|Governorate|Oblast|Krai|County|Municipality)$",
    re.IGNORECASE,
)


def _strip_administrative_suffix(value: str | None) -> str | None:
    """Drop a trailing administrative word, so "Jawa Timur Province" is "Jawa Timur"."""
    if value is None:
        return None
    return _ADMIN_SUFFIXES.sub("", value).strip() or None


@dataclass(frozen=True)
class Place:
    """One reverse-geocoded address, one field per Nominatim level.

    Every supported level Nominatim returned is kept, so a caller picks the ones it
    wants rather than being handed one rendering.

    Attributes:
        city: City name.
        town: Town name.
        village: Village name.
        hamlet: Hamlet name.
        isolated_dwelling: Name of an isolated dwelling.
        suburb: Suburb name.
        borough: Borough name.
        quarter: Quarter name.
        neighbourhood: Neighbourhood name.
        city_district: District within a city.
        county: County name.
        municipality: Municipality name.
        district: Administrative district name.
        state_district: District within a state.
        state: State name.
        province: Province name.
        region: Region name.
        country: Country name.
        country_code: ISO 3166-1 alpha-2 country code as supplied.
        iso_state: ISO subdivision code when supplied.

    Each field is an optional constructor input and defaults to None when the
    service does not supply that address level.

    Examples:
        >>> place = Place(city="Malang", city_district="Kedungkandang", state="Jawa Timur", country_code="id")
        >>> place.city, place.state, place.country_code
        ('Malang', 'Jawa Timur', 'id')
    """

    city: str | None = None
    town: str | None = None
    village: str | None = None
    hamlet: str | None = None
    isolated_dwelling: str | None = None
    suburb: str | None = None
    borough: str | None = None
    quarter: str | None = None
    neighbourhood: str | None = None
    city_district: str | None = None
    county: str | None = None
    municipality: str | None = None
    district: str | None = None
    state_district: str | None = None
    state: str | None = None
    province: str | None = None
    region: str | None = None
    country: str | None = None
    country_code: str | None = None
    iso_state: str | None = None

    def to_address(self) -> str:
        """Build a human-readable address below the state level.

        Returns:
            Comma-separated populated-place and district fields in declaration
            order, excluding state-level fields, country, and country codes.

        Examples:
            >>> place.to_address()
            'Malang, Kedungkandang'
        """
        excluded = {
            "state",
            "province",
            "region",
            "state_district",
            "country",
            "country_code",
            "iso_state",
        }
        parts = []
        for field in fields(self):
            if field.name in excluded:
                continue
            value = getattr(self, field.name)
            if value is not None:
                parts.append(value)
        return ", ".join(parts)

    def to_dict(self) -> dict[str, str | None]:
        """Flatten this place into the four fields a manifest row holds.

        Returns:
            {
                "address": everything below the state level,
                "state/province": the coarsest level below country,
                "country": country name,
                "country_code": ISO 3166-1 alpha-2 code,
            }
            A field Nominatim did not return reads as None.
        """
        return {
            "address": self.to_address(),
            "state/province": _strip_administrative_suffix(
                self.state or self.province or self.region or self.state_district
            ),
            "country": self.country,
            "country_code": self.country_code,
        }

    @classmethod
    def from_coordinate(cls, latitude: float, longitude: float) -> Place | None:
        """Reverse geocode one WGS84 coordinate.

        Args:
            latitude: Latitude in WGS84 degrees.
            longitude: Longitude in WGS84 degrees.

        Returns:
            Resolved place, or None when the service has no result or cannot
            be reached.

        Raises:
            ValueError: Latitude is outside [-90, 90].
        """
        address = reverse_geocode(latitude, longitude)
        if address is None:
            return None
        known = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in address.items() if key in known})


def reverse_geocode(latitude: float, longitude: float) -> dict[str, str] | None:
    """Return Nominatim address fields for one WGS84 coordinate.

    Results share a cache at two decimal places, approximately a one-kilometre
    grid. Network and service failures return None.

    Args:
        latitude: Latitude in WGS84 degrees.
        longitude: Longitude in WGS84 degrees.

    Returns:
        Raw address fields, or None when no result is available.

    Raises:
        ValueError: Latitude is outside [-90, 90].
    """
    from geopy.exc import GeopyError

    latitude, longitude = validate_wgs84_coordinate(latitude, longitude)
    try:
        return _request_nominatim_address(round(latitude, 2), round(longitude, 2))
    except GeopyError:
        return None


@functools.lru_cache(maxsize=256)
def _request_nominatim_address(
    latitude: float,
    longitude: float,
) -> dict[str, str] | None:
    """Ask Nominatim about one coordinate, returning None for no match."""
    from geopy.geocoders import Nominatim

    client = Nominatim(user_agent=_USER_AGENT)
    # Geopy infers sentinel/bool defaults too narrowly; the default adapter is synchronous.
    location = cast(
        "Location | None",
        client.reverse((latitude, longitude), timeout=5, language="en"),  # pyright: ignore[reportArgumentType]
    )
    if location is None:
        return None
    address = location.raw.get("address", {})
    return {str(key): str(value) for key, value in address.items()}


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
    import geopandas as gpd
    import pandas as pd

    features = _request_nominatim_places(query.strip(), limit)

    places = gpd.GeoDataFrame.from_features(
        features, crs="EPSG:4326", columns=pd.Index([*_NOMINATIM_COLUMNS, "geometry"])
    )

    return typed(places)


_NOMINATIM_COLUMNS = ("display_name", "class", "type", "osm_type", "osm_id")


@functools.lru_cache(maxsize=64)
def _request_nominatim_places(query: str, limit: int) -> tuple[dict[str, Any], ...]:
    """Ask Nominatim for places named `query`, as GeoJSON features."""
    from geopy.geocoders import Nominatim

    # Geopy types its sentinel defaults too narrowly for these arguments.
    client: Any = Nominatim(user_agent=_USER_AGENT)
    locations: list[Location] | None = client.geocode(
        query,
        exactly_one=False,
        limit=limit,
        geometry="geojson",
        timeout=10,
        language="en",
    )

    features = []
    for location in locations or []:
        properties = {column: location.raw[column] for column in _NOMINATIM_COLUMNS}
        features.append(
            {
                "type": "Feature",
                "properties": properties,
                "geometry": location.raw["geojson"],
            }
        )

    return tuple(features)
