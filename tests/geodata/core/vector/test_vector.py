"""`rows.gs` dates a table by its dated rows; timeless rows do not widen it."""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
from shapely.geometry import box


def test_timespan_envelopes_dated_rows_only():
    rows = gpd.GeoDataFrame(
        {
            "datetime": ["2025-01-01", None, "2025-02-01"],
            "start_datetime": [None, "0001-01-01T00:00:00Z", None],
            "end_datetime": [None, "9999-12-31T23:59:59Z", None],
        },
        geometry=[box(0, 0, 1, 1)] * 3,
        crs="EPSG:4326",
    )

    assert rows.gs.timespan == (pd.Timestamp("2025-01-01"), pd.Timestamp("2025-02-01"))


def test_an_undated_table_has_no_timespan():
    rows = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs="EPSG:4326")

    assert rows.gs.timespan is None
    assert rows.gs.region.timespan is None
