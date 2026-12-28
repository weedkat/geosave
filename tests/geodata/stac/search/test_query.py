from __future__ import annotations

from datetime import datetime

import pytest

from geosave.geodata.stac import StacQuery
from geosave.utils.timespan import Timespan


def test_query_rejects_bbox_and_intersects_together() -> None:
    with pytest.raises(ValueError, match="bbox.*intersects"):
        StacQuery(
            collections=["example"],
            bbox=(0, 0, 1, 1),
            intersects={"type": "Point", "coordinates": [0, 0]},
        )


def test_and_filter_requires_both_expressions_and_keeps_the_original_query():
    query = StacQuery(collections=["s2"])
    clear = query.and_filter("eo:cloud_cover < 20")
    snow_free = query.and_filter("s2:snow_cover = 0")

    combined = clear.and_filter("s2:snow_cover = 0")

    assert query.filter is None
    assert combined.to_search_params().get("filter") == {
        "op": "and",
        "args": [clear.filter, snow_free.filter],
    }


def test_set_region_preserves_polygon_and_replaces_selectors():
    from odc.geo.geom import Geometry

    from geosave.geodata.region.region import GeoRegion

    polygon = Geometry(
        {"type": "Polygon", "coordinates": [[[0, 0], [100, 0], [0, 100], [0, 0]]]},
        "EPSG:3857",
    )
    region = GeoRegion.from_geometry(polygon, timespan="2024-02")
    query = StacQuery(
        collections=["s2"], bbox=(0, 0, 1, 1), datetime="2020"
    ).and_filter("eo:cloud_cover < 20")

    changed = query.set_region(region)

    assert changed.intersects == polygon.to_crs("EPSG:4326").json
    assert changed.bbox is None
    assert changed.datetime == (
        datetime(2024, 2, 1),
        datetime(2024, 2, 29, 23, 59, 59, 999999),
    )
    assert changed.filter == query.filter
    assert query.bbox == (0, 0, 1, 1)

    timeless = changed.set_region(region.set_time(None))

    assert timeless.intersects == changed.intersects
    assert "datetime" not in timeless.to_search_params()
    assert region.timespan == Timespan.parse("2024-02")
