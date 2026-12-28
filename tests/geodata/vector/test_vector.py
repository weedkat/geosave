"""Observation times on GeoDataFrames."""

import geopandas as gpd
import pytest
from shapely.geometry import box

from geosave.errors import VectorValidationError
from geosave.geodata.vector.rules.features import valid_timespan
from geosave.utils.timespan import Timespan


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
    assert rows.gs.timespan == Timespan.parse(("2025-01-01T00:00", "2025-02-01T00:00"))
    assert rows[["geometry"]].gs.timespan is None


def test_default_validation_checks_geometry_and_time_can_be_checked_separately():
    rows = gpd.GeoDataFrame(
        {"datetime": [None], "geometry": [None]}, geometry="geometry", crs=4326
    )
    for data in (rows, rows.iloc[0]):
        with pytest.raises(VectorValidationError, match="geometry is missing"):
            data.gs.validate()
        data.gs.validate(valid_timespan)
