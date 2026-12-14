"""Build PySTAC Items for dated regions and link existing assets."""

from datetime import UTC, datetime

import dask.config
import pystac
import pytest

import geosave as gs
from geosave.geodata.region.region import GeoRegion
from geosave.geodata.stac import StacItem
from tests.geodata.conftest import _refuse, build_raster

EO = "https://stac-extensions.github.io/eo/v1.1.0/schema.json"


def test_item_covers_the_region_at_its_instant():
    # Datetimes, since a date string covers its whole period.
    instant = datetime.fromisoformat("2025-06-01T09:17:00+07:00")
    region = GeoRegion.from_bbox(
        (110.0, -7.0, 111.0, -6.0), timespan=(instant, instant)
    )

    item = StacItem.from_region(
        region, id="scene", properties={"platform": "sentinel-2b"}
    )

    assert isinstance(item, pystac.Item)
    assert item.id == "scene"
    assert item.datetime == datetime(2025, 6, 1, 2, 17, tzinfo=UTC)
    assert item.bbox == [110.0, -7.0, 111.0, -6.0]
    assert item.geometry is not None
    assert item.geometry["type"] == "Polygon"
    assert item.assets == {}

    assert item.to_dict()["properties"] == {
        "datetime": "2025-06-01T02:17:00Z",
        "platform": "sentinel-2b",
    }


def test_item_over_a_period_states_its_start_and_end():
    region = build_raster(times=2).gs.region.set_time("2025-06-01T01:00+07:00")
    given = {"eo:cloud_cover": 12.5}

    item = StacItem.from_region(region, id="scene", properties=given)

    assert item.datetime is None
    assert item.properties == {
        "eo:cloud_cover": 12.5,
        "start_datetime": "2025-05-31T18:00:00Z",
        "end_datetime": "2025-05-31T18:00:59.999999Z",
    }
    # The footprint is the projected extent, restated in WGS84.
    assert item.bbox == pytest.approx(
        list(region.extent.to_crs("EPSG:4326").boundingbox)
    )
    assert given == {"eo:cloud_cover": 12.5}


def test_timeless_region_is_refused():
    with pytest.raises(ValueError, match="timespan"):
        StacItem.from_region(build_raster().gs.region, id="scene")


def test_item_links_existing_rasters_from_file_metadata(tmp_path):
    raster = build_raster(times=1, packed=True).isel(time=0)
    raster["red"].attrs["long_name"] = "Red reflectance"
    red = tmp_path / "red.tif"
    nir = tmp_path / "nir.tif"
    gs.io.write_cog(raster[["red"]], red)
    gs.io.write_geotiff(raster[["nir"]], nir)
    item = StacItem.from_region(raster.gs.region, id="scene")
    item.add_asset("metadata", pystac.Asset("metadata.json"))
    item.stac_extensions = [EO]

    with dask.config.set(scheduler=_refuse):
        asset = item.add_raster_asset("red", href=red, with_eo=True)
        other = item.add_raster_asset("nir", nir, with_proj=False, with_raster=False)

    assert list(item.assets) == ["metadata", "red", "nir"]
    assert other.media_type == pystac.MediaType.GEOTIFF
    assert not other.extra_fields
    assert asset.extra_fields["eo:bands"][0]["name"] == "red"
    assert asset.href == str(red)
    assert asset.title == "Red reflectance"
    assert asset.media_type == pystac.MediaType.COG
    assert asset.roles == ["data"]
    assert asset.extra_fields["proj:code"] == "EPSG:32749"
    assert asset.extra_fields["proj:shape"] == [2, 2]
    (band,) = asset.extra_fields["raster:bands"]
    assert band["data_type"] == "uint16"
    assert band["scale"] == raster["red"].attrs["scale_factor"]
    assert EO in item.stac_extensions
    assert len(item.stac_extensions) == len(set(item.stac_extensions))
