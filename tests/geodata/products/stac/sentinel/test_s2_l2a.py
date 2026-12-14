"""Sentinel-2 L2A reflectance and class IDs under each provider’s band names."""

from datetime import datetime

import dask.config
import numpy as np
import pystac
import pytest
import rasterio
from odc.geo.geobox import GeoBox
from pystac_client import Client
from rasterio.transform import from_origin

import geosave as gs
from geosave.geodata.products.stac.sentinel.s2_l2a import (
    SCL_CLASS_MAP,
    Provider,
    Sentinel2L2A,
)
from geosave.geodata.region.region import GeoRegion
from tests.conftest import build_dataset
from tests.geodata.conftest import create_file_items
from tests.geodata.stac.search.test_api import answer

GRID = GeoBox((4, 4), from_origin(500000, 10000, 10, 10), "EPSG:32649")
CLASSES = np.array([[4, 9], [3, 11]], dtype="uint16")


def write_item(
    tmp_path,
    provider: Provider,
    *,
    item_id: str | None = None,
    baseline: str = "05.10",
    day: datetime = datetime(2024, 12, 31),
    red: np.ndarray | None = None,
    green: np.ndarray | None = None,
    scl: np.ndarray | None = None,
) -> pystac.Item:
    """Write 10 m reflectance and 20 m SCL under a provider's asset keys."""
    footprint = GRID.extent.to_crs("EPSG:4326").geom
    collection = "sentinel-2-l2a"
    baseline_key = "s2:processing_baseline"
    asset_keys = {}

    if provider is Provider.element84:
        collection = "sentinel-2-c1-l2a"
        asset_keys = {"B04": "red", "B03": "green", "B02": "blue", "SCL": "scl"}
    elif provider is Provider.cdse:
        baseline_key = "processing:version"
        asset_keys = {
            "B04": "B04_10m",
            "B03": "B03_10m",
            "B02": "B02_10m",
            "SCL": "SCL_20m",
        }

    item = pystac.Item(
        item_id or f"{provider.name}-{day:%Y%m%dT%H%M%S}",
        footprint.__geo_interface__,
        list(footprint.bounds),
        day,
        {baseline_key: baseline},
        collection=collection,
    )
    if provider is Provider.cdse:
        # CDSE states each acquisition's interval, not only its instant.
        item.properties.update(
            start_datetime=f"{day:%Y-%m-%d}T10:30:00Z",
            end_datetime=f"{day:%Y-%m-%d}T10:30:05Z",
        )
    for band, common_name in [
        ("B04", "red"),
        ("B03", "green"),
        ("B02", "blue"),
        ("SCL", None),
    ]:
        if common_name is None:
            pixels = CLASSES if scl is None else scl
            resolution = 20
            fields = {}
        else:
            pixels = np.full((4, 4), 2000, dtype="uint16")
            if band == "B04" and red is not None:
                pixels = red
            if band == "B03" and green is not None:
                pixels = green
            resolution = 10
            fields = {"eo:bands": [{"name": band, "common_name": common_name}]}
        key = asset_keys.get(band, band)
        path = tmp_path / f"{item.id}-{key}.tif"
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            count=1,
            dtype="uint16",
            height=pixels.shape[0],
            width=pixels.shape[1],
            crs="EPSG:32649",
            transform=from_origin(500000, 10000, resolution, resolution),
        ) as dst:
            dst.write(pixels, 1)
        item.add_asset(
            key,
            pystac.Asset(
                str(path), media_type=pystac.MediaType.GEOTIFF, extra_fields=fields
            ),
        )
    return item


def refuse(*args, **kwargs):
    raise AssertionError("loading must stay lazy")


def test_tree_groups_shifted_bands_by_resolution_and_applies_product_stamps(tmp_path):
    shifted = GRID.translate_pix(0.5, 0)
    grids = {"B04": GRID, "B08": shifted, "SCL": GRID.zoom_out(2)}
    reflectance = np.arange(2500, 2516, dtype="uint16").reshape(4, 4)
    paths = {}
    for band, grid in grids.items():
        values = CLASSES if band == "SCL" else reflectance
        data = build_dataset({band: (("y", "x"), values)}, grid)
        paths[band] = gs.io.write_cog(data, tmp_path / f"{band}.tif")

    product = Sentinel2L2A(bands=list(grids))
    item = next(create_file_items(paths, collection=product.collection))
    item.properties["s2:processing_baseline"] = "05.10"
    region = GeoRegion.from_geometry(GRID[1:3, 1:3].extent)

    with dask.config.set(scheduler=refuse):
        tree = product.load_tree(region, items=[item])
        tree.gs.validate()

    optical, quality = tree.leaves
    assert set(optical.data_vars) == {"B04", "B08"}
    assert optical.gs.geobox == GRID[1:3, 1:3]
    assert quality.SCL.gs.geobox == grids["SCL"]
    np.testing.assert_allclose(optical.B04.gs.mask_and_scale()[0, 0, 0], 0.1505)
    np.testing.assert_array_equal(quality.SCL[0], CLASSES)
    assert quality.SCL.gs.flags.class_map == SCL_CLASS_MAP


def test_a_solar_day_mosaic_fills_only_nodata_from_overlapping_items(tmp_path):
    provider = Provider.planetary_computer
    early = write_item(
        tmp_path,
        provider,
        day=datetime(2024, 12, 31, 3),
        red=np.tile([2000, 0, 3000, 0], (4, 1)).astype("uint16"),
    )
    late = write_item(
        tmp_path,
        provider,
        day=datetime(2024, 12, 31, 3, 1),
        red=np.tile([0, 4000, 5000, 0], (4, 1)).astype("uint16"),
    )
    product = Sentinel2L2A(bands=["B04"], provider=provider)
    with dask.config.set(scheduler=refuse):
        daily = product.load(REGION, geobox=GRID, items=[early, late])

    assert daily.sizes["time"] == 1
    np.testing.assert_array_equal(daily.B04[0, 0], [2000, 4000, 3000, 0])
    np.testing.assert_allclose(
        daily.gs.mask_and_scale().B04[0, 0], [0.1, 0.3, 0.2, np.nan]
    )


@pytest.mark.parametrize("provider", list(Provider))
def test_a_solar_day_mosaic_fills_each_band_independently(tmp_path, provider):
    early = write_item(
        tmp_path,
        provider,
        day=datetime(2024, 12, 31, 3),
        red=np.tile([1000, 0, 3000, 3000], (4, 1)).astype("uint16"),
        green=np.tile([2000, 2000, 0, 0], (4, 1)).astype("uint16"),
        scl=np.array([[9, 4], [0, 0]], dtype="uint16"),
    )
    late = write_item(
        tmp_path,
        provider,
        day=datetime(2024, 12, 31, 3, 1),
        red=np.tile([4000, 4000, 4000, 0], (4, 1)).astype("uint16"),
        green=np.full((4, 4), 5000, dtype="uint16"),
        scl=np.full((2, 2), 6, dtype="uint16"),
    )
    tomorrow = write_item(tmp_path, provider, day=datetime(2025, 1, 1, 3))
    product = Sentinel2L2A(
        bands=["B04", "B03", "SCL"],
        provider=provider,
        chunks={"time": 2, "y": 2, "x": 2},
    )

    with dask.config.set(scheduler=refuse):
        daily = product.load(REGION, geobox=GRID, items=[late, early, tomorrow])

    assert daily.B04.chunks == ((2,), (2, 2), (2, 2))
    assert daily.B04.gs.nodata == 0
    assert daily.SCL.gs.flags.class_map == SCL_CLASS_MAP
    daily = daily.compute()

    # The later Item fills missing red in column 2 and green in columns 3 and 4.
    np.testing.assert_array_equal(daily.B04[0, 0], [1000, 4000, 3000, 3000])
    np.testing.assert_array_equal(daily.B03[0, 0], [2000, 2000, 5000, 5000])
    np.testing.assert_array_equal(daily.SCL[0, 0], [9, 9, 4, 4])
    np.testing.assert_allclose(daily.B04.gs.mask_and_scale()[0, 0], [0, 0.3, 0.2, 0.2])

    # Filling missing SCL in the lower half leaves reflectance unchanged.
    np.testing.assert_array_equal(daily.SCL[0, 2], 6)
    np.testing.assert_array_equal(daily.B04[0, 2], daily.B04[0, 0])
    np.testing.assert_array_equal(daily.B04[1], 2000)


def test_simultaneous_tiles_use_item_id_order_and_keep_the_quality_dtype(tmp_path):
    provider = Provider.planetary_computer
    first = write_item(tmp_path, provider, scl=np.full((2, 2), 9, dtype="uint16"))
    second = write_item(
        tmp_path,
        provider,
        day=datetime(2024, 12, 31, 0, 1),
        red=np.full((4, 4), 3000, dtype="uint16"),
    )
    second.datetime = first.datetime
    for item in (first, second):
        item.assets["SCL"].extra_fields["raster:bands"] = [{"data_type": "uint8"}]

    scene = Sentinel2L2A(bands=["B04", "SCL"]).load(
        REGION, geobox=GRID, items=[second, first]
    )

    assert scene.sizes["time"] == 1
    assert scene.SCL.dtype == np.uint8
    np.testing.assert_array_equal(scene.SCL, 9)
    np.testing.assert_array_equal(scene.B04, 2000)


@pytest.mark.parametrize("provider", list(Provider))
def test_every_provider_loads_one_dataset_of_every_band(tmp_path, provider):
    product = Sentinel2L2A(
        bands=["B04", "B03", "B02", "SCL"],
        provider=provider,
        chunks={"time": 1, "y": 2, "x": 2},
    )
    item = write_item(tmp_path, provider)

    with dask.config.set(scheduler=refuse):
        image = product.load(REGION, geobox=GRID, items=[item])

    assert list(image.data_vars) == ["B04", "B03", "B02", "SCL"]
    assert image.odc.geobox == GRID
    assert image.B04.chunks == ((1,), (2, 2), (2, 2))
    assert image.B04.attrs["common_name"] == "red"
    packing = image.B04.gs.packing
    assert (packing.scale_factor, packing.add_offset, packing.fill_value) == (
        1e-4,
        -0.1,
        0,
    )
    np.testing.assert_allclose(image[["B04"]].gs.mask_and_scale().B04.values, 0.1)

    # SCL keeps its class IDs when 20 m pixels land on the 10 m grid.
    assert image.SCL.gs.flags.class_map == SCL_CLASS_MAP
    assert (
        image.SCL.gs.flags.color_map[6] == "#0000FF"
    )  # Water in the Sentinel-2 palette.
    expected = CLASSES.repeat(2, axis=0).repeat(2, axis=1)
    np.testing.assert_array_equal(image.SCL.isel(time=0).values, expected)
    assert image.SCL.attrs.get("scale_factor", 1) == 1


@pytest.mark.parametrize(
    ("baseline", "offset"), [("03.00", 0.0), ("04.00", -0.1), ("05.10", -0.1)]
)
def test_packing_follows_the_processing_baseline(tmp_path, baseline, offset):
    for provider in Provider:
        product = Sentinel2L2A(bands=["B04"], provider=provider)
        item = write_item(tmp_path, provider, baseline=baseline)

        raw = product.load(REGION, geobox=GRID, items=[item])
        assert raw.B04.gs.packing.add_offset == offset


def test_baselines_on_both_sides_of_04_00_are_refused(tmp_path):
    provider = Provider.planetary_computer
    product = Sentinel2L2A(
        bands=["B04"], provider=provider, chunks={"time": 1, "y": 2, "x": 2}
    )
    items = [
        write_item(tmp_path, provider, baseline="03.00", day=datetime(2022, 1, 20)),
        write_item(tmp_path, provider, baseline="04.00", day=datetime(2022, 1, 30)),
    ]

    with pytest.raises(ValueError, match="B04.*incompatible source scale/offset"):
        product.load(REGION, geobox=GRID, items=items)


def test_explicit_scale_and_offset_apply_to_each_requested_band(tmp_path):
    item = write_item(tmp_path, Provider.planetary_computer)
    item.assets["B04"].extra_fields["raster:bands"] = [
        {"scale": 0.0002, "offset": 0, "unit": "1"}
    ]
    item.assets["B02"].extra_fields["bands"] = [{"raster:offset": -0.05}]

    raw = Sentinel2L2A(bands=["B02", "B03", "B04"]).load(
        REGION, geobox=GRID, items=[item]
    )
    image = raw.gs.mask_and_scale().compute()

    assert list(image.data_vars) == ["B02", "B03", "B04"]
    assert raw.B04.attrs["units"] == "1"
    np.testing.assert_allclose(image.B02, 0.15)
    np.testing.assert_allclose(image.B03, 0.1)
    np.testing.assert_allclose(image.B04, 0.4)


def test_already_applied_earth_search_offset_is_not_subtracted_again(tmp_path):
    item = write_item(tmp_path, Provider.element84)
    item.properties["earthsearch:boa_offset_applied"] = True
    item.assets["red"].extra_fields["raster:bands"] = [{"scale": 1e-4, "offset": -0.1}]
    product = Sentinel2L2A(bands=["B04"], provider=Provider.element84)

    image = product.load(REGION, geobox=GRID, items=[item])

    np.testing.assert_array_equal(image.B04, 2000)
    np.testing.assert_allclose(image.B04.gs.mask_and_scale(), 0.2)
    assert item.assets["red"].extra_fields["raster:bands"][0]["offset"] == -0.1


def test_only_contributing_bands_must_agree_on_packing(tmp_path):
    provider = Provider.planetary_computer
    items = [
        write_item(tmp_path, provider, day=datetime(2025, 1, 1)),
        write_item(tmp_path, provider, day=datetime(2025, 1, 2)),
    ]
    items[1].assets["B04"].extra_fields["raster:bands"] = [{"scale": 0.0002}]
    product = Sentinel2L2A(
        bands=["B04"],
    )

    with pytest.raises(ValueError, match="B04.*incompatible source scale/offset"):
        product.load(REGION, geobox=GRID, items=items)

    image = Sentinel2L2A(bands=["B03"]).load(REGION, geobox=GRID, items=items)
    np.testing.assert_allclose(image.B03.gs.mask_and_scale(), 0.1)


@pytest.mark.parametrize("provider", [Provider.cdse, Provider.planetary_computer])
def test_scl_uses_the_declared_byte_dtype_across_stac_versions(tmp_path, provider):
    item = write_item(tmp_path, provider)
    if provider is Provider.cdse:
        item.assets["SCL_20m"].extra_fields["data_type"] = "uint8"
    else:
        item.assets["SCL"].extra_fields["raster:bands"] = [{"data_type": "uint8"}]

    result = Sentinel2L2A(bands=["SCL"], provider=provider).load(
        REGION, geobox=GRID, items=[item]
    )

    assert result.SCL.dtype == np.uint8
    assert result.SCL.gs.flags.class_map == SCL_CLASS_MAP


def test_scl_does_not_require_reflectance_metadata(tmp_path):
    provider = Provider.planetary_computer
    item = write_item(tmp_path, provider)
    del item.properties["s2:processing_baseline"]
    product = Sentinel2L2A(
        bands=["SCL"],
    )

    quality = product.load(REGION, geobox=GRID, items=[item])

    assert quality.SCL.gs.flags.class_map == SCL_CLASS_MAP
    assert quality.SCL.gs.nodata == 0
    with pytest.raises(ValueError, match="lacks an offset for B04"):
        Sentinel2L2A(bands=["B04"]).load(REGION, geobox=GRID, items=[item])


@pytest.mark.parametrize("provider", list(Provider))
def test_version_selects_the_processing_of_each_tile(tmp_path, monkeypatch, provider):
    original = write_item(tmp_path, provider, item_id="original", baseline="05.09")
    reprocessed = write_item(
        tmp_path,
        provider,
        item_id="reprocessed",
        baseline="05.10",
        red=np.full((4, 4), 3000, dtype="uint16"),
    )
    neighbor = write_item(tmp_path, provider, item_id="neighbor", baseline="05.09")
    items = [original, reprocessed, neighbor]
    for item, tile in zip(items, ["31UFT", "31UFT", "31UFS"], strict=True):
        item.properties["platform"] = "sentinel-2a"
        if provider is Provider.planetary_computer:
            item.properties["s2:mgrs_tile"] = tile
        else:
            item.properties["grid:code"] = f"MGRS-{tile}"

    catalog = Client(id="local", description="Two versions and a neighboring tile")
    answer(monkeypatch, catalog, items)
    monkeypatch.setattr(Client, "open", lambda *args, **kwargs: catalog)

    product = Sentinel2L2A(bands=["B04"], provider=provider, groupby="id")
    assert product.filter_items(items) == [reprocessed, neighbor]
    assert product.search(REGION) == [reprocessed, neighbor]
    image = product.load(REGION)

    assert image.odc.crs == "EPSG:32649"
    assert image.odc.geobox.resolution.x == 10
    assert sorted(image.B04[:, 0, 0].values) == [2000, 3000]

    selected = [original, reprocessed]
    image = product.load(REGION, items=selected)
    assert sorted(image.B04[:, 0, 0].values) == [2000, 3000]

    product.version = "05.09"
    assert product.search(REGION) == [original, neighbor]
    np.testing.assert_array_equal(product.load(REGION).B04, 2000)
    np.testing.assert_array_equal(product.load(REGION, items=[reprocessed]).B04, 3000)

    product.version = None
    assert product.search(REGION) == items


def test_bands_outside_the_product_are_refused(tmp_path):
    item = write_item(tmp_path, Provider.planetary_computer)

    with pytest.raises(ValueError, match="not a Sentinel-2 L2A band"):
        Sentinel2L2A(bands=["B04", "B10"]).load(REGION, geobox=GRID, items=[item])


def test_no_items_are_refused():
    product = Sentinel2L2A(
        bands=["B04"],
    )

    with pytest.raises(ValueError, match="no Sentinel-2 L2A acquisition"):
        product.load(REGION, geobox=GRID, items=[])


@pytest.mark.integration
@pytest.mark.parametrize("provider", [Provider.planetary_computer, Provider.element84])
def test_a_provider_loads_a_region(provider):
    region = GeoRegion.from_bbox(
        (5.10, 52.05, 5.13, 52.08), timespan=("2023-07-31", "2023-07-31")
    )
    product = Sentinel2L2A(bands=["B04", "B08", "SCL"], provider=provider, groupby="id")

    items = product.search(region)
    image = product.load(region, items=items)

    assert image.sizes["time"] == len(items)
    assert set(image.time.dt.strftime("%Y-%m-%d").values) == {"2023-07-31"}
    assert image.B04.gs.packing.add_offset == -0.1
    assert image.SCL.gs.flags.class_map == SCL_CLASS_MAP


def create_region_product(tmp_path, *, bands=None, **options) -> Sentinel2L2A:
    """A product whose search returns two local acquisitions."""
    provider = Provider.planetary_computer
    product = Sentinel2L2A(
        bands=bands or ["B04", "B03", "B02", "SCL"],
        provider=provider,
        chunks=options.pop("chunks", {"time": 1, "y": 2, "x": 2}),
        **options,
    )
    items = [
        write_item(tmp_path, provider, day=datetime(2024, 12, 31)),
        write_item(tmp_path, provider, day=datetime(2025, 1, 1)),
    ]
    product.search = lambda region: items
    return product


REGION = GeoRegion.from_geometry(GRID.extent, timespan=("2024-12-31", "2025-01-01"))
