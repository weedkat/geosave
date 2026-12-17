"""GeoJSON features and single-layer GeoPackage files."""

from __future__ import annotations

import json

import geopandas as gpd
import pytest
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


@pytest.mark.parametrize("remote", [False, True])
def test_overwrite_replaces_the_entire_geopackage(tmp_path, bucket, remote) -> None:
    path = UPath(bucket if remote else tmp_path) / "survey.gpkg"
    plots = gpd.GeoDataFrame(geometry=[Point(0, 0)], crs=4326)
    plots.gs.to_geopackage(path, layer="original")

    plots.attrs["title"] = "New survey"
    plots.gs.to_geopackage(path, layer="updated", overwrite=True)

    # Opening without a layer name requires exactly one layer.
    assert open_vector(path).attrs == plots.attrs
    assert open_vector(path, layer="updated").attrs == plots.attrs


def test_vector_read_requires_geometry(tmp_path) -> None:
    plots = gpd.GeoDataFrame({"class": [1]}, geometry=[Point(0, 0)], crs=4326)
    path = plots.gs.to_geojson(tmp_path / "plots.geojson")

    with pytest.raises(ValueError, match="geometry"):
        open_vector(path, engine_options={"read_geometry": False})
