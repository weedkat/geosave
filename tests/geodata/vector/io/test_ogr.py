"""GeoJSON and GeoPackage read and write through the shared OGR writer."""

from __future__ import annotations

import json

import geopandas as gpd
from shapely.geometry import Point, box
from upath import UPath

from geosave.geodata.io.openers import open_vector


def test_geojson_writes_to_a_remote_url(bucket: str) -> None:
    plots = gpd.GeoDataFrame(
        [{"name": "a"}], geometry=[box(0, 0, 1, 1)], crs="EPSG:4326"
    )

    written = plots.gs.to_geojson(f"{bucket}/plots.geojson")

    assert written == UPath(f"{bucket}/plots.geojson")
    stored = json.loads(written.read_text())
    assert [feature["properties"]["name"] for feature in stored["features"]] == ["a"]


def test_a_geopackage_writes_to_a_remote_url(bucket: str) -> None:
    plots = gpd.GeoDataFrame(
        {"class": [1, 2]}, geometry=[Point(0, 0), Point(1, 1)], crs="EPSG:4326"
    )

    written = plots.gs.to_geopackage(f"{bucket}/survey.gpkg")

    assert written == UPath(f"{bucket}/survey.gpkg")
    assert open_vector(written)["class"].tolist() == [1, 2]
