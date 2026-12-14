"""Observation times on GeoDataFrames."""

import geopandas as gpd
import pandas as pd
from shapely.geometry import box


def test_timespan_envelopes_dated_rows_only():
    rows = gpd.GeoDataFrame(
        {
            "datetime": ["2025-01-01", None, None],
            "start_datetime": [None, None, "2025-01-27"],
            "end_datetime": [None, None, "2025-02-01"],
        },
        geometry=[box(0, 0, 1, 1)] * 3,
        crs="EPSG:4326",
    )

    assert rows.iloc[1].gs.timespan is None
    assert rows.gs.timespan == (pd.Timestamp("2025-01-01"), pd.Timestamp("2025-02-01"))
    assert rows[["geometry"]].gs.timespan is None
