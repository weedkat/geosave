"""Place search: a place name becomes rows a region is built from."""

from __future__ import annotations

from typing import Any

import pytest
from geopy.exc import GeocoderTimedOut
from geopy.geocoders import Nominatim
from geopy.location import Location

import geosave as gs
from geosave.geodata.region.geocode import Address, _request_places, reverse_geocode

_MENTENG = {
    "display_name": "Menteng, Central Jakarta, Indonesia",
    "class": "boundary",
    "type": "administrative",
    "osm_type": "relation",
    "osm_id": 7212895,
    "geojson": {
        "type": "Polygon",
        "coordinates": [
            [
                [106.82, -6.21],
                [106.85, -6.21],
                [106.85, -6.18],
                [106.82, -6.18],
                [106.82, -6.21],
            ]
        ],
    },
}
_VILLAGE = {
    "display_name": "Menteng, Bogor, Indonesia",
    "class": "place",
    "type": "village",
    "osm_type": "node",
    "osm_id": 4832362563,
    "geojson": {"type": "Point", "coordinates": [106.80, -6.60]},
}


@pytest.fixture
def nominatim(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    responses: list[dict[str, Any]] = []

    def geocode(self: Nominatim, query: str, **kwargs: Any) -> list[Location]:
        return [Location(raw["display_name"], (0, 0), raw) for raw in responses]

    monkeypatch.setattr(Nominatim, "geocode", geocode)
    _request_places.cache_clear()

    return responses


def test_search_places_rows_build_a_region(nominatim: list[dict[str, Any]]) -> None:
    nominatim.extend([_MENTENG, _VILLAGE])

    places = gs.search_places("Menteng")

    assert places.crs == "EPSG:4326"
    assert places["osm_type"].tolist() == ["relation", "node"]
    assert places.geom_type.tolist() == ["Polygon", "Point"]

    region = places.iloc[0].gs.region.set_time("2019-08")

    assert region.extent.geom.equals(places.geometry.iloc[0])
    assert region.timespan is not None


def test_search_places_without_a_match_is_an_empty_table(
    nominatim: list[dict[str, Any]],
) -> None:
    places = gs.search_places("nowhere")

    assert places.empty
    assert places.crs == "EPSG:4326"
    assert "display_name" in places.columns


def test_editing_a_result_leaves_the_cached_answer_intact(
    nominatim: list[dict[str, Any]],
) -> None:
    nominatim.append(_MENTENG)

    gs.search_places("Menteng")["display_name"] = "changed"

    assert gs.search_places("Menteng")["display_name"][0] == _MENTENG["display_name"]


def test_reverse_geocode_raises_offline_and_caches_the_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0

    def reverse(self: Nominatim, query: tuple[float, float], **kwargs: Any) -> Location:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise GeocoderTimedOut()
        names = {"village": "Pujon", "county": "Malang", "country_code": "id"}
        return Location("Pujon, Malang", query, {"address": names})

    monkeypatch.setattr(Nominatim, "reverse", reverse)
    reverse_geocode.cache_clear()
    try:
        with pytest.raises(GeocoderTimedOut):
            reverse_geocode(-7.98, 112.63)

        address = Address(
            "Pujon, Malang", city="Pujon", county="Malang", country_code="id"
        )
        assert reverse_geocode(-7.98, 112.63) == address
        assert reverse_geocode(-7.98, 112.63) == address
        assert attempts == 2
    finally:
        reverse_geocode.cache_clear()
