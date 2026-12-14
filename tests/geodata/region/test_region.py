"""Where and when data exists, independently of a pixel grid."""

from __future__ import annotations

from datetime import datetime

import geopandas as gpd
import pytest
import shapely
from odc.geo.geobox import GeoBox
from odc.geo.geom import BoundingBox, point

from geosave.geodata.region.geocode import Place
from geosave.geodata.region.region import GeoRegion


def test_a_region_checks_geographic_bounds_and_keeps_a_projected_box() -> None:
    with pytest.raises(ValueError, match="antimeridian"):
        GeoRegion.from_bbox((170, -2, -170, 2))

    with pytest.raises(ValueError, match="Longitude"):
        GeoRegion.from_bbox(BoundingBox(181, 0, 182, 1, crs="EPSG:4326"))

    projected = BoundingBox(500_000, 0, 500_100, 100, crs="EPSG:32633")
    region = GeoRegion.from_bbox(projected)

    assert region.extent.boundingbox == projected


def test_a_region_covers_every_feature_of_a_vector() -> None:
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


def test_setting_time_expands_partial_dates_and_preserves_exact_instants() -> None:
    region = GeoRegion.from_geometry(point(13, 52, "EPSG:4326"))
    instant = datetime.fromisoformat("2024-02-29T09:17:00.123456+07:00")

    season = region.set_time(("2024-02", "2024-12"))
    dated = season.set_time((instant, instant))

    assert region.timespan is None
    assert season.timespan == (
        datetime(2024, 2, 1),
        datetime(2024, 12, 31, 23, 59, 59, 999999),
    )
    assert dated.timespan == (instant, instant)
    assert dated.extent == region.extent


def test_invalid_times_cannot_silently_change_a_search() -> None:
    region = GeoRegion.from_bbox((12, 51, 14, 53), timespan="2025-06")

    with pytest.raises(ValueError, match="end"):
        region.set_time("2025-07/2025-06")

    with pytest.raises(ValueError, match="end"):
        GeoRegion(region.extent, (datetime(2025, 7, 1), datetime(2025, 6, 1)))

    with pytest.raises(ValueError, match="fractional"):
        region.set_time("2025-06-01T01:02:03.123456789Z")

    with pytest.raises(TypeError, match="timespan"):
        region.set_time(datetime(2025, 6, 1))  # type: ignore[arg-type]


def test_region_formats_an_observation_id_and_an_optional_grid() -> None:
    region = GeoRegion.from_geometry(
        point(13.405, 52.52, "EPSG:4326"), timespan="20250601/20250611"
    )
    grid = GeoBox.from_bbox(
        BoundingBox(500000, 5000000, 500040, 5000060, crs="EPSG:32633"),
        resolution=10,
    )

    assert (
        region.format("{start:%Y%m%d}-{end:%Y%m%d}_{mgrs}") == "20250601-20250611_33UUU"
    )
    assert region.format("{lat:.2f}_{lon:.3f}_{epsg}") == "52.52_13.405_4326"
    assert (
        region.format("{epsg}_{res:.0f}_{width:.0f}x{height:.0f}", geobox=grid)
        == "32633_10_40x60"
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
    region = GeoRegion.from_geometry(point(13, 52, "EPSG:4326"))

    place = region.locate()

    assert place == Place(city="Berlin")
    assert asked[0] == pytest.approx((52, 13), abs=1e-3)
