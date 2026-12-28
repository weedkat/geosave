"""`row.gs` dates and places one row, and says why a plain row has no known CRS."""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from geosave.errors import VectorValidationError
from geosave.geodata.vector.catalog import create_catalog
from geosave.utils.timespan import Timespan
from tests.geodata.stac.conftest import entry


def test_an_item_row_reads_its_region_in_wgs84():
    catalog = create_catalog([entry()])

    region = catalog.iloc[0].gs.region

    assert region.crs == "EPSG:4326"
    assert region.timespan == Timespan.parse(("2025-01-01T00:00", "2025-01-01T00:00"))


def test_a_plain_row_reads_as_wgs84():
    fields = gpd.GeoDataFrame(
        {"crop": ["maize"], "datetime": ["2025-06-01"]},
        geometry=[box(13, 52, 14, 53)],
        crs="EPSG:4326",
    )

    region = fields.iloc[0].gs.region

    assert region.crs == "EPSG:4326"
    assert region.extent.geom.equals(fields.geometry.iloc[0])
    assert region.timespan == Timespan.parse(("2025-06-01T00:00", "2025-06-01T00:00"))


def test_a_projected_row_is_refused():
    fields = gpd.GeoDataFrame(
        {"crop": ["maize"]},
        geometry=[box(500000, 5800000, 500100, 5800100)],
        crs="EPSG:32633",
    )

    with pytest.raises(VectorValidationError, match="outside longitude and latitude"):
        fields.iloc[0].gs.region


def test_a_series_without_geometry_has_no_gs():
    with pytest.raises(AttributeError, match="geometry"):
        pd.Series([1, 2]).gs


def test_a_row_explores_as_one_layer_with_its_columns():
    fields = gpd.GeoDataFrame(
        {"crop": ["maize"]}, geometry=[box(13, 52, 14, 53)], crs="EPSG:4326"
    )

    viewer = fields.iloc[0].gs.explore()

    try:
        (layer,) = viewer.layers
        assert layer.columns == ["crop"]
        assert layer.source_frame.crs == "EPSG:4326"
    finally:
        viewer.close()
