"""Where and when data exists: the region a search or a load reads."""

from __future__ import annotations

from datetime import datetime, timezone

import geopandas as gpd
import pandas as pd
import pytest
from odc.geo.geom import point

from geosave.geodata.core.region import GeoRegion
from geosave.geodata.utils.geocode import Place


def _region() -> GeoRegion:
    return GeoRegion.from_geometry(point(13, 52, "EPSG:4326"), timespan="2025-06-11")


def test_setting_the_time_keeps_the_geometry_and_original_region() -> None:
    region = _region()

    month = region.set_time("2025-06")

    assert month.extent == region.extent
    start, end = month.timespan
    assert pd.Timestamp(start) == pd.Timestamp("2025-06-01")
    assert end == datetime(2025, 6, 30, 23, 59, 59, 999999)
    assert region.timespan == _region().timespan
    assert month is not region


def test_an_region_covers_every_feature_of_a_vector() -> None:
    import geopandas as gpd
    import shapely

    fields = gpd.GeoDataFrame(
        geometry=[
            shapely.box(500_000, 0, 500_100, 100),
            shapely.box(500_300, 0, 500_400, 50),
        ],
        crs="EPSG:32633",
    )

    from_frame = GeoRegion.from_geometry(fields, timespan="2024-07")
    from_series = GeoRegion.from_geometry(fields.geometry)

    assert from_frame.extent.geom.equals(fields.geometry.union_all())
    assert from_frame.crs == "EPSG:32633"
    assert from_series.extent == from_frame.extent
    assert from_frame.timespan is not None


def test_region_formats_place_and_time_through_a_template() -> None:
    region = _region().set_time("2025-06-01/2025-06-11")

    assert (
        region.format("{lat:.4f}N_{lon:.4f}E_{start:%Y%m%d}-{end:%Y%m%d}")
        == "52.0000N_13.0000E_20250601-20250611"
    )
    assert region.format("{start:%Y}/{start:%m}/{epsg}") == "2025/06/4326"
    assert region.format("{width:.0f}x{height:.0f}") == "0x0"


def test_a_region_names_the_mgrs_square_of_its_centroid() -> None:
    berlin = GeoRegion.from_geometry(
        point(13.405, 52.52, "EPSG:4326"), timespan="2025-06-01"
    )

    assert berlin.mgrs == "33UUU"
    assert berlin.format("{start:%Y%m%d}_{mgrs}") == "20250601_33UUU"


def test_region_formats_explicit_grid_without_changing_location() -> None:
    from odc.geo.geobox import GeoBox
    from odc.geo.geom import BoundingBox

    region = _region()
    grid = GeoBox.from_bbox(
        BoundingBox(500000, 5000000, 500040, 5000060, crs="EPSG:32633"),
        resolution=10,
    )

    assert (
        region.format(
            "{lat:.2f}_{lon:.2f}_{epsg}_{res:.0f}_{width:.0f}x{height:.0f}",
            geobox=grid,
        )
        == "52.00_13.00_32633_10_40x60"
    )
    assert region.format("{epsg}_{width:.0f}x{height:.0f}") == "4326_0x0"
    with pytest.raises(ValueError, match="res"):
        region.format("{res}")


def test_locate_geocodes_the_centroid(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[tuple[float, float]] = []

    def resolve(latitude: float, longitude: float) -> Place:
        asked.append((latitude, longitude))
        return Place(city="Berlin")

    monkeypatch.setattr(Place, "from_coordinate", resolve)

    place = _region().locate()

    assert place == Place(city="Berlin")
    assert asked[0] == pytest.approx((52, 13), abs=1e-3)


def test_frame_region_unions_geometry_and_envelopes_only_dated_rows():
    import shapely

    frame = gpd.GeoDataFrame(
        {"datetime": ["2025-01-01", None, "2025-02-01"]},
        geometry=[
            shapely.box(0, 0, 10, 10),
            shapely.box(20, 0, 30, 10),
            shapely.box(0, 20, 10, 30),
        ],
        crs="EPSG:3857",
    )
    region = frame.gs.region
    assert region.extent.geom.equals(frame.geometry.union_all())
    assert region.crs == "EPSG:3857"
    assert region.timespan == (pd.Timestamp("2025-01-01"), pd.Timestamp("2025-02-01"))
    assert frame.iloc[[1]].gs.region.timespan is None


def test_catalog_region_ignores_published_timeless_bounds():
    from datetime import datetime, UTC
    import pystac
    from geosave.geodata.stac import create_catalog
    from geosave.geodata.core.vector.utils.time import TIMELESS

    geometry = GeoRegion.from_bbox((0, 0, 1, 1)).extent.json
    timeless = pystac.Item(
        "dem",
        geometry,
        [0, 0, 1, 1],
        None,
        {},
        start_datetime=TIMELESS[0],
        end_datetime=TIMELESS[1],
    )
    dated = pystac.Item(
        "scene", geometry, [0, 0, 1, 1], datetime(2025, 1, 1, tzinfo=UTC), {}
    )
    assert create_catalog([timeless]).gs.region.timespan is None
    mixed = create_catalog([timeless, dated])
    assert mixed.gs.region.timespan == mixed.iloc[1].gs.region.timespan


@pytest.mark.parametrize(
    "value, expected",
    [
        ("2024-02", (datetime(2024, 2, 1), datetime(2024, 2, 29, 23, 59, 59, 999999))),
        (
            "2025-12",
            (datetime(2025, 12, 1), datetime(2025, 12, 31, 23, 59, 59, 999999)),
        ),
        (
            ("2025-05", "2025-06"),
            (datetime(2025, 5, 1), datetime(2025, 6, 30, 23, 59, 59, 999999)),
        ),
    ],
)
def test_set_time_expands_partial_dates(value, expected):
    assert _region().set_time(value).timespan == expected


def test_set_time_preserves_exact_daterange_endpoints():
    from geosave.geodata.utils.datetime import DateRange

    span: DateRange = (
        datetime(2025, 5, 2, 10, 30, tzinfo=timezone.utc),
        datetime(2025, 6, 4, 15, 45, tzinfo=timezone.utc),
    )
    assert _region().set_time(span).timespan == span


def test_set_time_none_clears_time_without_changing_place():
    region = _region()
    timeless = region.set_time(None)
    assert timeless.timespan is None
    assert timeless.extent == region.extent
    assert region.timespan is not None
