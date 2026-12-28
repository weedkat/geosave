"""Build PySTAC Items for dated regions or rasters and link saved assets."""

from datetime import UTC, datetime

import dask.config
import numpy as np
import pystac
import pytest
import rasterio
from odc.geo.geobox import GeoBox
from odc.geo.xr import xr_coords

import geosave as gs
from geosave.geodata.io.openers import open_raster
from geosave.geodata.region.region import GeoRegion
from tests.conftest import build_dataset
from tests.geodata.conftest import _refuse, assign_cells, build_raster

EO = "https://stac-extensions.github.io/eo/v1.1.0/schema.json"


def test_item_covers_the_region_at_its_instant():
    # Datetimes, since a date string covers its whole period.
    instant = datetime.fromisoformat("2025-06-01T09:17:00+07:00")
    region = GeoRegion.from_bbox(
        (110.0, -7.0, 111.0, -6.0), timespan=(instant, instant)
    )

    item = gs.stac.StacItem.from_region(
        region, format_id="scene", properties={"platform": "sentinel-2b"}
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
    region = build_raster(times=2).gs.region.set_time(
        "2025-06-01T01:00:00+07:00/2025-06-01T01:00:30+07:00"
    )
    given = {"eo:cloud_cover": 12.5}

    item = gs.stac.StacItem.from_region(
        region, format_id="{start:%Y%m%dT%H%M%S}-{end:%S}", properties=given
    )

    assert item.id == "20250531T180000-30"
    assert item.datetime is None
    assert item.properties == {
        "eo:cloud_cover": 12.5,
        "start_datetime": "2025-05-31T18:00:00Z",
        "end_datetime": "2025-05-31T18:00:30Z",
    }
    # The footprint is the projected extent, restated in WGS84.
    assert item.bbox == pytest.approx(
        list(region.extent.to_crs("EPSG:4326").boundingbox)
    )
    assert given == {"eo:cloud_cover": 12.5}


def test_timeless_region_is_refused():
    with pytest.raises(ValueError, match="timespan"):
        gs.stac.StacItem.from_region(build_raster().gs.region, format_id="scene")


@pytest.mark.parametrize("size", [0, 2])
def test_xarray_constructors_take_one_observation(size):
    series = build_raster(times=2).isel(time=slice(size))
    with pytest.raises(ValueError, match="one observation"):
        gs.stac.StacItem.from_ds(series)
    with pytest.raises(ValueError, match="one observation"):
        gs.stac.StacItem.from_da(series.red)


def test_xarray_metadata_only_preserves_the_instant():
    scene = (
        build_raster(times=1)
        .chunk()
        .assign_coords(
            time=[np.datetime64("2025-06-01T01:02:03.456789")],
        )
    )
    with dask.config.set(scheduler=_refuse):
        dataset = gs.stac.StacItem.from_ds(scene)
        array = gs.stac.StacItem.from_da(scene.red)

    assert dataset.id == array.id == gs.stac.StacItem.from_region(scene.gs.region).id
    for item in (dataset, array):
        assert not item.assets
        assert item.datetime == datetime(2025, 6, 1, 1, 2, 3, 456789, tzinfo=UTC)


def test_dataset_discovery_fields_become_item_properties(tmp_path):
    scene = build_raster(times=1).assign_attrs(
        title="Forest cover",
        summary="Yearly cover",
        keywords="forest, cover",
        license="CC-BY-4.0",
    )
    expected = {
        "title": "Forest cover",
        "description": "Yearly cover",
        "keywords": ["forest", "cover"],
        "license": "CC-BY-4.0",
    }

    item = gs.stac.StacItem.from_ds(scene, save_to=tmp_path)
    stacked = gs.stac.StacItem.from_da(scene.to_dataarray("band"))
    with open_raster(item.assets["red"].href) as restored:
        reopened = gs.stac.StacItem.from_ds(restored)

    for described in (item, stacked, reopened):
        assert expected.items() <= described.properties.items()

    plain = gs.stac.StacItem.from_ds(scene.drop_attrs(deep=False))
    assert not expected.keys() & plain.properties.keys()


def test_from_da_saves_one_cog_with_the_selected_key_and_options(tmp_path):
    red = build_raster(times=1).red
    item = gs.stac.StacItem.from_da(
        red,
        format_id="scene",
        key="image",
        save_to=tmp_path,
        cog_options={"compress": "LZW"},
    )

    path = tmp_path / "scene" / "image.tif"
    assert list(item.assets) == ["image"]
    assert item.assets["image"].href == str(path)
    assert item.assets["image"].media_type == pystac.MediaType.COG
    assert item.assets["image"].extra_fields["eo:bands"][0]["name"] == "red"
    with rasterio.open(path) as stored:
        assert stored.compression.name == "lzw"

    with pytest.raises(FileExistsError):
        gs.stac.StacItem.from_da(red, format_id="scene", key="image", save_to=tmp_path)

    gs.stac.StacItem.from_da(
        red + 1, format_id="scene", key="image", save_to=tmp_path, overwrite=True
    )
    with rasterio.open(path) as stored:
        np.testing.assert_array_equal(stored.read(1), red.isel(time=0) + 1)


def test_from_da_uses_data_for_an_unnamed_band(tmp_path):
    band = build_raster(times=1).red.rename(None)
    item = gs.stac.StacItem.from_da(band, save_to=tmp_path)
    assert item.assets["data"].href == str(tmp_path / item.id / "data.tif")


def test_from_ds_writes_only_spatial_bands_with_their_own_storage_dtype(tmp_path):
    scene = build_raster(times=1).assign(
        quality=("time", [3]),
        time_bnds=(("time", "bounds"), [[0, 1]]),
    )
    scene["nir"] = scene.nir.astype("float32")
    item = gs.stac.StacItem.from_ds(
        scene,
        format_id="scene-{res:g}m-{start:%Y%m%d}",
        save_to=tmp_path,
        cog_options={"compress": "LZW"},
    )

    assert item.id == "scene-10m-20250601"
    assert "quality" not in item.properties
    assert list(item.assets) == ["red", "nir"]
    for key, asset in item.assets.items():
        assert asset.href == str(tmp_path / item.id / f"{key}.tif")
        assert asset.media_type == pystac.MediaType.COG
        with rasterio.open(asset.href) as stored:
            assert stored.compression.name == "lzw"
            assert stored.dtypes == (scene[key].dtype.name,)
            np.testing.assert_array_equal(stored.read(1), scene[key].isel(time=0))


def test_generated_cog_paths_are_checked_before_writing(tmp_path):
    scene = build_raster(times=1)
    with pytest.raises(ValueError, match="component"):
        gs.stac.StacItem.from_da(scene.red, key="../red", save_to=tmp_path)
    with pytest.raises(ValueError, match="component"):
        gs.stac.StacItem.from_ds(scene.rename(nir="../nir"), save_to=tmp_path)
    with pytest.raises(ValueError, match="distinct asset keys"):
        gs.stac.StacItem.from_ds(scene.rename(red=1, nir="1"), save_to=tmp_path)
    assert not list(tmp_path.iterdir())


def test_remote_cog_conflict_leaves_the_other_assets_unpublished(bucket):
    scene = build_raster(times=1)
    gs.stac.StacItem.from_da(scene.red, format_id="scene", save_to=bucket)
    with pytest.raises(FileExistsError):
        gs.stac.StacItem.from_ds(scene, format_id="scene", save_to=bucket)

    # The missing variable can still be published without overwriting anything.
    gs.stac.StacItem.from_da(scene.nir, format_id="scene", save_to=bucket)


def test_invalid_stac_class_name_never_creates_or_replaces_a_cog(tmp_path):
    cover = (build_raster(times=1).red > 0).astype("uint8").rename("cover")
    invalid = cover.copy()
    invalid.gs.class_map = {0: "water", 1: "tree.cover"}

    with pytest.raises(ValueError, match=r"tree\.cover"):
        gs.stac.StacItem.from_da(invalid, format_id="scene", save_to=tmp_path)
    assert not list(tmp_path.rglob("*.tif"))

    gs.stac.StacItem.from_da(cover, format_id="scene", save_to=tmp_path)
    path = tmp_path / "scene" / "cover.tif"
    original = path.read_bytes()

    # A later variable's invalid legend must also protect earlier files.
    replacement = (1 - cover).to_dataset(name="cover").assign(quality=invalid)
    with pytest.raises(ValueError, match=r"tree\.cover"):
        gs.stac.StacItem.from_ds(
            replacement, format_id="scene", save_to=tmp_path, overwrite=True
        )
    assert path.read_bytes() == original
    assert not (path.parent / "quality.tif").exists()


def test_from_region_supplies_dates_and_properties_for_an_undated_file(tmp_path):
    path = build_raster().gs.to_geotiff(tmp_path / "image.tif")
    instant = datetime.fromisoformat("2025-06-01T01:00:00+07:00")
    with open_raster(path) as scene:
        region = scene.gs.region.set_time((instant, instant))
    item = gs.stac.StacItem.from_region(region, properties={"platform": "sentinel-2b"})
    item.add_geotiff_asset("data", path)

    assert item.id.endswith("_20250531T180000")
    assert item.properties["platform"] == "sentinel-2b"
    assert item.assets["data"].media_type == pystac.MediaType.GEOTIFF
    assert item.assets["data"].href == str(path)


def test_linking_a_saved_cog_keeps_the_supplied_dates(tmp_path):
    path = build_raster().gs.to_cog(tmp_path / "20250601_image.tif")
    with open_raster(path) as scene:
        region = scene.gs.region
    item = gs.stac.StacItem.from_region(region, format_id="first")
    assert item.id == "first"
    assert item.datetime == datetime(2025, 6, 1, tzinfo=UTC)
    corrected = gs.stac.StacItem.from_region(region.set_time("2025-05"))
    corrected.add_geotiff_asset("image", path)
    assert corrected.datetime is None
    assert corrected.properties["start_datetime"] == "2025-05-01T00:00:00Z"


def test_default_ids_distinguish_adjacent_grids_and_hours_in_one_mgrs_square():
    grid = GeoBox.from_bbox(
        (500_000.0, 9_000_000.0, 500_060.0, 9_000_060.0), crs="EPSG:32749", shape=(6, 6)
    )
    series = build_dataset(
        {"cover": (("time", "y", "x"), np.zeros((2, 6, 6), dtype="uint8"))},
        grid,
        time=np.array(["2024-01-01T06", "2024-01-01T18"], dtype="datetime64[ns]"),
    ).chunk()
    morning = series.cover.isel(time=slice(0, 1))
    with dask.config.set(scheduler=_refuse):
        west = gs.stac.StacItem.from_da(morning.isel(x=slice(None, 3)))
        east = gs.stac.StacItem.from_da(morning.isel(x=slice(3, None)))
        evening = gs.stac.StacItem.from_da(series.cover.isel(time=1, x=slice(3, None)))

    assert west.id == "T49LEL_111.000136_-9.046291_20240101T060000"
    assert east.id == "T49LEL_111.000409_-9.046291_20240101T060000"
    assert evening.id == "T49LEL_111.000409_-9.046291_20240101T180000"


def test_items_keep_assigned_dates_and_grouped_bands_through_a_remote_catalog(bucket):
    created = datetime.fromisoformat("2025-06-01T12:30:00.123456+07:00")
    series = build_raster(times=2)
    items = []
    for index in range(series.sizes["time"]):
        scene = series.isel(time=index)
        item = gs.stac.StacItem.from_da(
            scene.to_dataarray("band"),
            format_id="image-{start:%Y%m%d}",
            key="image",
            save_to=bucket,
        )
        item.common_metadata.created = created
        items.append(item)

    catalog = gs.stac.create_catalog(items)
    path = catalog.stac.to_geoparquet(f"{bucket}/catalog.parquet")
    saved = gs.open_vector(path)
    assert saved.id.tolist() == ["image-20250601", "image-20250602"]
    first = saved.iloc[0].stac.to_item()
    for item in (first, saved.stac.to_items()[0]):
        assert datetime.fromisoformat(item.properties["created"]) == created
    with open_raster(first.assets["image"].href) as image:
        for name in ("red", "nir"):
            np.testing.assert_array_equal(image[name], series[name].isel(time=0))


def test_item_and_saved_cogs_keep_the_observation_period(tmp_path):
    day = (np.datetime64("2025-06-01"), np.datetime64("2025-06-02"))
    scene = assign_cells(build_raster(times=1), [day]).isel(time=0)
    item = gs.stac.StacItem.from_ds(scene, save_to=tmp_path)
    asset = item.assets["red"]

    assert item.datetime is None
    assert item.properties["start_datetime"] == "2025-06-01T00:00:00Z"
    with open_raster(asset.href) as restored:
        indexed = gs.stac.StacItem.from_ds(restored)
        assert indexed.properties == item.properties
        assert indexed.id == item.id
        assert restored.gs.timespan == scene.gs.timespan


def test_item_links_existing_geotiffs_on_their_own_grids(tmp_path):
    raster = build_raster(times=1).isel(time=0)
    red = tmp_path / "red.tif"
    mask = tmp_path / "mask.tif"
    grid = raster.gs.geobox
    for path, driver, box in [(red, "COG", grid), (mask, "GTiff", grid.zoom_out(2))]:
        with rasterio.open(
            path,
            "w",
            driver=driver,
            width=box.width,
            height=box.height,
            count=1,
            dtype="uint16",
            crs=box.crs,
            transform=box.transform,
        ) as dst:
            dst.write(raster.red.values[: box.height, : box.width], 1)
            if path == red:
                dst.scales = (0.0001,)
                dst.set_band_description(1, "red")
                dst.update_tags(1, long_name="Red reflectance")
            else:
                # A projection-only asset can have an incomplete class legend.
                dst.update_tags(flag_values="[0,1]", flag_meanings="water")

    item = gs.stac.StacItem.from_region(raster.gs.region, format_id="scene")
    item.add_asset("metadata", pystac.Asset("metadata.json"))
    item.stac_extensions = [EO]

    with dask.config.set(scheduler=_refuse):
        asset = item.add_geotiff_asset("red", href=red)
        other = item.add_geotiff_asset(
            "mask", mask, roles=[], with_raster=False, with_eo=False
        )

    assert list(item.assets) == ["metadata", "red", "mask"]
    assert other.roles == []
    assert other.media_type == pystac.MediaType.GEOTIFF
    assert other.extra_fields["proj:shape"] == [1, 1]
    assert "raster:bands" not in other.extra_fields
    assert "eo:bands" not in other.extra_fields
    assert asset.extra_fields["eo:bands"][0]["name"] == "red"
    assert asset.href == str(red)
    assert asset.title == "Red reflectance"
    assert asset.media_type == pystac.MediaType.COG
    assert asset.roles == ["data"]
    assert asset.extra_fields["proj:code"] == "EPSG:32749"
    assert asset.extra_fields["proj:shape"] == [2, 2]
    (band,) = asset.extra_fields["raster:bands"]
    assert band["data_type"] == "uint16"
    assert band["scale"] == 0.0001
    assert EO in item.stac_extensions
    assert len(item.stac_extensions) == len(set(item.stac_extensions))


def test_raster_and_item_merge_shared_and_per_band_flag_tags(tmp_path):
    raster = build_raster(times=1).isel(time=0).rename(red="cover", nir="quality")
    path = tmp_path / "classes.tif"
    (raster > 0).astype("uint8").gs.to_geotiff(path)
    with rasterio.open(path, "r+") as dst:
        dst.update_tags(flag_meanings="water land")
        dst.update_tags(1, flag_values="[0,1]")
        dst.update_tags(2, flag_values="[0,1]", flag_meanings="clear cloud")

    with open_raster(path) as opened:
        legends = [opened.cover.gs.class_map, opened.quality.gs.class_map]
    assert legends == [{0: "water", 1: "land"}, {0: "clear", 1: "cloud"}]

    item = gs.stac.StacItem.from_region(raster.gs.region, format_id="scene")
    asset = item.add_geotiff_asset("classes", path)
    for band, legend in zip(asset.extra_fields["raster:bands"], legends, strict=True):
        classes = band["classification:classes"]
        assert {entry["value"]: entry["name"] for entry in classes} == legend


def test_saved_assets_keep_their_native_grids_and_band_metadata(two_grid_items):
    items, fine, coarse = two_grid_items
    item = items[0]
    image = item.assets["image"]
    labels = item.assets["scl"]
    assert image.extra_fields["proj:shape"] == list(fine.gs.geobox.shape)
    assert labels.extra_fields["proj:shape"] == list(coarse.gs.geobox.shape)
    assert [band["name"] for band in image.extra_fields["eo:bands"]] == ["red", "nir"]
    classes = labels.extra_fields["raster:bands"][0]["classification:classes"]
    assert [entry["name"] for entry in classes] == ["land", "water"]
    with rasterio.open(image.href) as stored:
        assert stored.compression.name == "deflate"
    with open_raster(image.href) as restored:
        assert restored.attrs["license"] == fine.attrs["license"]

    tree = gs.stac.load_native([item], chunks={})
    reflectance, classification = [leaf.to_dataset() for leaf in tree.leaves]
    assert reflectance.red.gs.common_name == "red"
    assert reflectance.red.gs.center_wavelength == 0.665
    assert reflectance.red.dtype == fine.red.dtype
    assert reflectance.red.attrs["scale_factor"] == 0.0001
    assert reflectance.red.gs.nodata == 0
    assert classification.scl.gs.class_map == {1: "land", 2: "water"}


def test_strip_asset_keeps_the_selected_pixel_centers(tmp_path, scene):
    strip = scene.red.isel(time=0, y=slice(1, 2), x=slice(1, None, 2))
    item = gs.stac.StacItem.from_da(strip, save_to=tmp_path)
    asset = item.assets["red"]

    assert asset.extra_fields["eo:bands"][0]["name"] == "red"
    with rasterio.open(asset.href) as image:
        assert list(image.transform[:6]) == asset.extra_fields["proj:transform"]
        np.testing.assert_array_equal(image.read(1), strip.values)
        np.testing.assert_allclose(
            [image.xy(0, i)[0] for i in range(image.width)], strip.x.values, rtol=0
        )


@pytest.mark.parametrize("angle", [30, 90])
def test_rotated_cog_selection_keeps_its_footprint_on_the_item(tmp_path, scene, angle):
    grid = scene.gs.geobox.rotate(angle)
    source = scene.red.isel(time=0).assign_coords(xr_coords(grid))
    path = source.gs.to_cog(tmp_path / "source.tif")
    with open_raster(path) as opened:
        with dask.config.set(scheduler=_refuse):
            window = opened.isel(y=slice(1, 3), x=slice(2, 6))
            assert window.gs.geobox == grid[1:3, 2:6]
            strip = window.isel(x=slice(1, 2))
            expected = grid[1:3, 3:4]
            assert strip.gs.geobox == expected
            item = gs.stac.StacItem.from_ds(strip)

        saved = strip.gs.to_cog(tmp_path / "strip.tif")
    asset = item.add_geotiff_asset("data", saved)

    np.testing.assert_allclose(
        asset.extra_fields["proj:transform"], expected.transform[:6]
    )
    assert item.bbox == pytest.approx(
        list(expected.extent.to_crs("EPSG:4326").boundingbox)
    )
    with rasterio.open(asset.href) as image:
        np.testing.assert_allclose(image.transform, expected.transform)
        np.testing.assert_array_equal(image.read(1), source.values[1:3, 3:4])


def test_asset_describes_the_cog_written_from_decoded_pixels(tmp_path):
    packed = build_raster(times=1, packed=True).isel(time=0)
    for variable in packed.data_vars.values():
        variable.attrs["add_offset"] = np.float32(-0.1)

    decoded = packed.gs.mask_and_scale().chunk()
    # Stale Dataset attrs must not reapply packing to decoded measurements.
    decoded.attrs.update(packed.red.attrs)
    path = decoded.gs.to_cog(tmp_path / "measurements.tif")
    item = gs.stac.StacItem.from_ds(decoded)
    asset = item.add_geotiff_asset("image", path)

    with rasterio.open(asset.href) as stored:
        for index, key in enumerate(packed.data_vars):
            band = asset.extra_fields["raster:bands"][index]
            assert stored.dtypes[index] == band["data_type"] == "uint16"
            assert stored.scales[index] == band["scale"] == pytest.approx(0.0001)
            assert stored.offsets[index] == band["offset"] == pytest.approx(-0.1)
            assert stored.nodatavals[index] == band["nodata"] == 0
            np.testing.assert_array_equal(stored.read(index + 1), packed[key].values)

    with open_raster(asset.href) as restored:
        assert restored.red.attrs["_FillValue"].dtype == packed.red.dtype
        np.testing.assert_array_equal(restored.red, packed.red)


def test_item_keeps_stored_band_metadata(tmp_path):
    stored = build_raster(times=1, nodata=0).isel(time=0)
    source = stored.gs.mask_and_scale()

    item = gs.stac.StacItem.from_ds(source, format_id="scene")
    path = source.gs.to_cog(tmp_path / "image.tif")
    asset = item.add_geotiff_asset("image", path)

    assert list(item.assets) == ["image"]
    assert [band["name"] for band in asset.extra_fields["eo:bands"]] == ["red", "nir"]
    bands = asset.extra_fields["raster:bands"]
    with open_raster(asset.href, mask_and_scale=False) as restored:
        assert list(restored.data_vars) == ["red", "nir"]
        for name, band in zip(("red", "nir"), bands, strict=True):
            assert restored[name].dtype == band["data_type"] == "uint16"
            assert restored[name].gs.nodata == band["nodata"] == 0
            np.testing.assert_array_equal(restored[name].values.squeeze(), stored[name])
