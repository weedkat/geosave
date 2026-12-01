"""The rules of any vector name the rows that break them and the fix."""

from __future__ import annotations

import geopandas as gpd
import pytest
from shapely.geometry import Point

from geosave.geodata.core.vector.rules.vector import dated, valid_geometry
from geosave.geodata.errors import VectorValidationError


def build_rows(**columns) -> gpd.GeoDataFrame:
    """One Item row per entry of `id`, at the origin, with the Item columns."""
    count = len(columns["id"])
    fields = {"links": [[]] * count, "stac_extensions": [[]] * count}
    fields["assets"] = [{"image": {"href": "/data/image.tif"}}] * count
    fields.update(columns)
    return gpd.GeoDataFrame(fields, geometry=[Point(0, 0)] * count, crs=4326)


def test_valid_geometry_names_the_broken_row() -> None:
    rows = build_rows(id=["fine", "broken"])
    rows.loc[1, "geometry"] = None

    with pytest.raises(
        VectorValidationError,
        match=r"Rows 1 \(id 'broken'\): geometry is missing. Supply",
    ):
        rows.gs.validate(valid_geometry)


def test_dated_refuses_a_period_that_ends_before_it_starts():
    rows = build_rows(
        id=["invalid"],
        datetime=["2025-01-15"],
        start_datetime=["2025-02-01"],
        end_datetime=["2025-01-01"],
    )

    with pytest.raises(VectorValidationError, match="end_datetime precedes"):
        rows.gs.validate(dated)


def test_dated_refuses_a_period_with_one_bound():
    rows = build_rows(id=["half"], start_datetime=["2025-02-01"])

    with pytest.raises(VectorValidationError, match="state one of start_datetime"):
        rows.gs.validate(dated)


def test_dated_refuses_an_unparseable_time():
    rows = build_rows(id=["typo"], datetime=["2025-13-45"])

    with pytest.raises(VectorValidationError, match="datetime is not a datetime"):
        rows.gs.validate(dated)
