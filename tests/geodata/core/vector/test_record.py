"""`row.gs` dates and places one row, and says why a plain row has no known CRS."""

from __future__ import annotations

from datetime import UTC, datetime

import geopandas as gpd
import pandas as pd
import pystac
import pytest
from shapely.geometry import box, mapping

from geosave.geodata.core.vector.record import GeoRecord
from geosave.geodata.core.vector.utils.time import TIMELESS
from geosave.geodata.errors import VectorValidationError
from geosave.geodata.stac.catalog.items import create_catalog


def build_item(id: str, instant: datetime | None, **properties) -> pystac.Item:
    item = pystac.Item(
        id, mapping(box(13, 52, 14, 53)), [13, 52, 14, 53], instant, {}, **properties
    )
    item.add_asset("image", pystac.Asset(href=f"/data/{id}.tif"))
    return item


def test_an_item_row_reads_its_region_in_wgs84():
    catalog = create_catalog([build_item("scene", datetime(2025, 6, 1, tzinfo=UTC))])

    region = catalog.iloc[0].gs.region

    assert type(catalog.iloc[0].gs) is GeoRecord
    assert region.crs == "EPSG:4326"
    assert region.timespan == (pd.Timestamp("2025-06-01"), pd.Timestamp("2025-06-01"))


def test_a_timeless_row_has_no_timespan():
    timeless = build_item(
        "dem", None, start_datetime=TIMELESS[0], end_datetime=TIMELESS[1]
    )

    assert create_catalog([timeless]).iloc[0].gs.timespan is None


def test_a_plain_row_says_its_crs_is_lost():
    fields = gpd.GeoDataFrame(
        {"crop": ["maize"]}, geometry=[box(0, 0, 10, 10)], crs="EPSG:32633"
    )

    with pytest.raises(
        VectorValidationError, match=r"Rows 0: geometry has no known CRS"
    ):
        fields.iloc[0].gs.region
    assert fields.iloc[[0]].gs.region.crs == "EPSG:32633"


def test_a_series_without_geometry_has_no_gs():
    with pytest.raises(AttributeError, match="needs a 'geometry' field"):
        pd.Series([1, 2]).gs
