"""Place search: a place name becomes rows a region is built from."""

from __future__ import annotations

from typing import Any

import pytest
from geopy.geocoders import Nominatim
from geopy.location import Location

import geosave as gs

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
