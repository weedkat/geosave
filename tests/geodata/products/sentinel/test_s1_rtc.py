"""Sentinel-1 RTC backscatter under the provider’s polarization names."""

from datetime import datetime

import dask.config
import numpy as np
import pystac
import pytest
import rasterio
from odc.geo.geobox import GeoBox
from rasterio.transform import from_origin

from geosave.geodata.raster.products.sentinel.s1_rtc import NODATA, Sentinel1RTC
from geosave.geodata.region.region import GeoRegion
from geosave.utils.timespan import Timespan

GRID = GeoBox((4, 4), from_origin(500000, 10000, 10, 10), "EPSG:32649")

REGION = GeoRegion.from_geometry(GRID.extent)


def write_item(
    tmp_path,
    day: datetime = datetime(2024, 12, 31),
    *,
    vv: float = 0.25,
    vh: float = 0.04,
) -> pystac.Item:
    """Write VV and VH backscatter, one pixel of it fill, as an interval Item."""
    footprint = GRID.extent.to_crs("EPSG:4326").geom
    item = pystac.Item(
        f"rtc-{day:%Y%m%d}",
        footprint.__geo_interface__,
        list(footprint.bounds),
        day,
        {
            "start_datetime": f"{day:%Y-%m-%d}T22:10:00Z",
            "end_datetime": f"{day:%Y-%m-%d}T22:10:25Z",
            "sat:orbit_state": "ascending",
        },
        collection="sentinel-1-rtc",
    )
    for band, power in [("vv", vv), ("vh", vh)]:
        pixels = np.full((4, 4), power, dtype="float32")
        pixels[0, 0] = NODATA
        path = tmp_path / f"{item.id}-{band}.tif"
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            count=1,
            dtype="float32",
            height=4,
            width=4,
            crs="EPSG:32649",
            transform=GRID.transform,
        ) as dst:
            dst.write(pixels, 1)
        item.add_asset(
            band,
            pystac.Asset(str(path), media_type=pystac.MediaType.GEOTIFF),
        )
    return item


def refuse(*args, **kwargs):
    raise AssertionError("loading must stay lazy")


def test_backscatter_loads_lazily_into_one_dataset(tmp_path):
    product = Sentinel1RTC(bands=["VV", "VH"], chunks={"time": 1, "y": 2, "x": 2})
    item = write_item(tmp_path)

    with dask.config.set(scheduler=refuse):
        sar = product.load(REGION, geobox=GRID, items=[item])

    assert list(sar.data_vars) == ["VV", "VH"]
    assert sar.odc.geobox == GRID
    assert sar.VV.dtype == np.float32
    assert sar.VV.chunks == ((1,), (2, 2), (2, 2))
    # A 25-second acquisition is labelled by its instant.
    assert sar.gs.timespan == Timespan(datetime(2024, 12, 31), datetime(2024, 12, 31))

    decoded = sar.gs.mask_and_scale().isel(time=0)
    assert np.isnan(decoded.VV.values[0, 0])
    np.testing.assert_allclose(decoded.VH.values[1:, 1:], 0.04)


def test_backscatter_keeps_declared_raster_conversion(tmp_path):
    item = write_item(tmp_path)
    item.assets["vv"].extra_fields["raster:bands"] = [
        {"data_type": "float32", "scale": 2.0, "offset": 0.1, "unit": "1"}
    ]

    radar = Sentinel1RTC(bands=["VV"]).load(REGION, geobox=GRID, items=[item])

    assert radar.VV.attrs["units"] == "1"
    assert radar.VV.gs.nodata == NODATA
    assert radar.VV[0, 1, 1].compute().item() == pytest.approx(0.25)
    assert radar.gs.mask_and_scale().VV[0, 1, 1].compute().item() == pytest.approx(0.6)


def test_solar_day_across_midnight_fills_each_polarization(tmp_path):
    # At 111 degrees east both acquisitions fall on the same solar day.
    early = write_item(tmp_path, datetime(2024, 12, 31, 23), vh=NODATA)
    late = write_item(tmp_path, datetime(2025, 1, 1, 1), vv=0.0)
    product = Sentinel1RTC(bands=["VV", "VH"], chunks={"time": -1, "y": 2, "x": 2})
    daily = product.load(REGION, geobox=GRID, items=[late, early])

    assert daily.time.dt.strftime("%Y-%m-%d %H").values.tolist() == ["2024-12-31 23"]
    assert daily.VV.dtype == np.float32
    assert daily.VV.gs.nodata == NODATA
    assert daily.gs.geobox == GRID
    assert daily.VV.encoding["grid_mapping"] == "spatial_ref"
    np.testing.assert_allclose(daily.VV[0, 0], [NODATA, 0.25, 0.25, 0.25])
    np.testing.assert_allclose(daily.VH[0, 0], [NODATA, 0.04, 0.04, 0.04])


def test_a_region_loads_one_step_per_day(tmp_path):
    product = Sentinel1RTC(
        bands=["VV"],
    )
    items = [
        write_item(tmp_path, datetime(2024, 12, 31)),
        write_item(tmp_path, datetime(2025, 1, 12)),
    ]
    product.search = lambda region: items
    region = GeoRegion.from_geometry(GRID.extent, timespan=("2024-12-31", "2025-01-12"))

    sar = product.load(region)

    assert sar.time.dt.strftime("%Y-%m-%d").values.tolist() == [
        "2024-12-31",
        "2025-01-12",
    ]
    assert sar.odc.crs == "EPSG:32649"


def test_bands_outside_the_polarizations_are_refused(tmp_path):
    item = write_item(tmp_path)

    with pytest.raises(ValueError, match="not a Sentinel-1 RTC band"):
        Sentinel1RTC(bands=["VV", "B04"]).load(REGION, geobox=GRID, items=[item])


def test_no_items_are_refused():
    product = Sentinel1RTC(
        bands=["VV"],
    )

    with pytest.raises(ValueError, match="no Sentinel-1 RTC acquisition"):
        product.load(REGION, geobox=GRID, items=[])


@pytest.mark.integration
def test_planetary_computer_loads_ascending_passes():
    region = GeoRegion.from_bbox(
        (5.10, 52.05, 5.13, 52.08), timespan=("2023-07-01", "2023-07-31")
    )
    product = Sentinel1RTC(bands=["VV", "VH"], filter="sat:orbit_state = 'ascending'")

    sar = product.load(region)

    assert sar.sizes["time"] == 5
    assert sar.VV.dtype == np.float32
    scene = sar.isel(time=0).gs.mask_and_scale().compute()
    median = float(scene.VV.median())
    assert 0.01 < median < 1.0
