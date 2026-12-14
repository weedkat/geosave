"""Selected STAC Items load independently of discovery."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime as dt
from datetime import timezone

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from affine import Affine
from dask.callbacks import Callback
from odc.geo.geobox import GeoBox
from odc.geo.geom import BoundingBox

import geosave as gs
from geosave.geodata import stac
from geosave.geodata.io.openers import open_raster
from geosave.geodata.products.stac.load import load_dataset
from geosave.geodata.products.stac.stamps import (
    stamp_collection,
    stamp_observation_period,
    stamp_properties,
    stamp_raster,
)
from geosave.geodata.products.stac.stamps.period import PERIOD_REQUESTS
from geosave.geodata.raster.features import ndvi
from geosave.geodata.stac import StacQuery
from tests.conftest import build_dataset
from tests.geodata.conftest import build_raster, create_file_items


@pytest.fixture
def observation(tmp_path):
    grid = GeoBox.from_bbox(
        BoundingBox(500000, 5000000, 500040, 5000040, crs="EPSG:32633"), resolution=10
    )
    raster = build_dataset(
        {"red": (("y", "x"), np.arange(16, dtype="uint16").reshape(4, 4))}, grid
    )
    raster = raster.assign_coords(time=np.datetime64("2025-01-15"))
    path = gs.io.write_cog(raster, tmp_path / "red.tif")
    item = next(create_file_items({"red": path}))
    item.collection_id = "local"
    item.properties["eo:cloud_cover"] = 20.0
    return item, raster


def _add_coarse_asset(item, raster, tmp_path):
    """Give the Item a second asset on a grid twice as coarse."""
    coarse = build_dataset(
        {"swir": (("y", "x"), np.full((2, 2), 7, dtype="uint16"))},
        raster.gs.geobox.zoom_out(2),
    )
    coarse = coarse.assign_coords(time=np.datetime64("2025-01-15"))
    path = gs.io.write_cog(coarse, tmp_path / "swir.tif")
    for key, asset in next(create_file_items({"swir": path})).assets.items():
        item.add_asset(key, asset)
    return coarse


def test_fused_properties_publish_under_the_requested_keys(observation, tmp_path):
    item, raster = observation
    item.properties["eo_cloud_cover"] = 91.0
    item.properties["platform"] = "test"
    other = item.clone()
    other.id = "second"
    other.properties["eo:cloud_cover"] = 40.0

    loaded = stac.load_dataset(
        [item, other],
        geobox=raster.gs.geobox,
        groupby="time",
        chunks={},
        with_properties=[
            "eo:cloud_cover",
            {"key": "platform", "name": "sensor", "dtype": "str"},
            "unreported",
        ],
        stamps=[stamp_properties],
    )

    assert list(loaded.data_vars) == ["red"]
    assert isinstance(loaded.red.data, da.Array)
    assert loaded.gs.stac_coords == {
        "eo:cloud_cover": "eo_cloud_cover",
        "platform": "sensor",
        "unreported": "unreported",
    }

    (published,) = loaded.gs.publish_items(tmp_path, id_template="fused")

    assert published.properties == {"eo:cloud_cover": 30.0, "platform": "test,test"}
    assert list(published.assets) == ["red"]


def test_signing_happens_at_load_without_mutating_items(observation):
    item, raster = observation
    original = item.assets["red"].href
    item.assets["red"].href = "https://unsigned.test/red.tif"
    urls = []

    def sign(url):
        urls.append(url)
        return original

    loaded = stac.load_dataset([item], geobox=raster.gs.geobox, patch_url=sign)
    np.testing.assert_array_equal(loaded.red.values[0], raster.red.values)
    assert urls == ["https://unsigned.test/red.tif"]
    assert item.assets["red"].href == "https://unsigned.test/red.tif"


def test_same_date_items_mosaic_by_default_and_stay_apart_by_id(observation):
    entry, raster = observation
    other = entry.clone()
    other.id = "second"
    mosaic = stac.load_dataset([entry, other], geobox=raster.gs.geobox)
    assert mosaic.sizes["time"] == 1
    separate = stac.load_dataset([entry, other], geobox=raster.gs.geobox, groupby="id")
    assert separate.sizes["time"] == 2


def test_custom_stamp_can_use_metadata_from_an_earlier_stamp(observation):
    item, raster = observation
    item.assets["red"].extra_fields["eo:bands"] = [
        {"name": "B04", "common_name": "red"}
    ]

    def stamp_title(ds, items, stac_cfg):
        assert items[0] is item
        return ds.assign_attrs(title=f"{items[0].id} {ds.red.attrs['common_name']}")

    loaded = load_dataset(
        iter([item]), like=raster, stamps=["eo", stamp_title], chunks={}
    )

    assert loaded.attrs["title"] == f"{item.id} red"
    assert loaded.gs.geobox == raster.gs.geobox


def test_unknown_stamp_is_rejected_before_loading():
    with pytest.raises(KeyError, match="missing_stamp"):
        load_dataset([], stamps=["missing_stamp"])


@pytest.mark.parametrize("location", ["raster:bands", "asset", "bands"])
def test_storage_metadata_applies_before_loading_without_a_stamp(observation, location):
    item, raster = observation
    fields = item.assets["red"].extra_fields
    del fields["raster:bands"]
    storage = {"data_type": "uint16", "nodata": 0}
    if location == "asset":
        fields.update(storage)
    else:
        fields[location] = [storage]
    original = deepcopy(fields)

    tasks = []
    with Callback(pretask=lambda *args: tasks.append(args[0])):
        loaded = load_dataset([item], like=raster, chunks={})

    assert not tasks
    assert item.assets["red"].extra_fields == original
    assert loaded.red.dtype == np.uint16
    assert loaded.red.gs.nodata == 0
    np.testing.assert_allclose(loaded.gs.mask_and_scale().red[0, 0, :2], [np.nan, 1])


def test_native_multiband_load_uses_asset_defaults_and_band_overrides(
    observation, tmp_path
):
    _, raster = observation
    pair = raster.assign(nir=raster.red.copy())
    path = gs.io.write_cog(pair, tmp_path / "reflectance.tif")
    item = next(create_file_items({"reflectance": path}, collection="local"))
    fields = item.assets["reflectance"].extra_fields
    del fields["raster:bands"], fields["eo:bands"]
    fields.update(
        data_type="uint16",
        nodata=0,
        bands=[
            {"name": "red", "raster:scale": 0.0001},
            {"name": "nir", "nodata": 1, "raster:scale": 0.0002},
        ],
    )
    cfg = {"local": {"aliases": {"nir": ("reflectance", 2)}}}
    tree = stac.load_native(
        [item],
        bands=["reflectance.1", "nir"],
        stac_cfg=cfg,
        chunks={},
        stamps=["raster"],
    )

    scene = tree["grid_0"]
    assert scene["reflectance.1"].gs.nodata == 0
    assert scene.nir.gs.nodata == 1
    assert scene.nir.gs.packing.scale_factor == 0.0002
    decoded = scene.gs.mask_and_scale()
    np.testing.assert_allclose(decoded["reflectance.1"][0, 0, :2], [np.nan, 0.0001])
    np.testing.assert_allclose(decoded.nir[0, 0, :2], [0, np.nan])


def test_per_band_stamps_leave_a_wavelength_stack_unchanged(local_catalog):
    client, region, grid, _ = local_catalog
    items = client.search_items(StacQuery(collections=["local"]).set_region(region))
    cfg = {
        "local": {
            "assets": {"reflectance": {"dims": ["wavelength", "y", "x"]}},
            "coords": {"wavelength": [665, 842]},
        }
    }

    scene = stac.load_dataset(
        items, geobox=grid, stac_cfg=cfg, stamps=["eo", "raster"], chunks={}
    )

    # Red and NIR have different scales. Neither describes the whole stack.
    assert scene.reflectance.dims == ("time", "wavelength", "y", "x")
    assert scene.reflectance.gs.spectral is None
    assert "scale_factor" not in scene.reflectance.attrs


def test_named_asset_config_overrides_stac_storage(observation):
    item, raster = observation
    fields = item.assets["red"].extra_fields
    del fields["raster:bands"]
    fields.update(data_type="uint16", nodata=0)
    cfg = {"local": {"assets": {"red": {"data_type": "int16", "nodata": 1}}}}
    original = deepcopy(cfg)

    loaded = load_dataset([item], like=raster, stac_cfg=cfg)

    assert cfg == original
    assert loaded.red.dtype == np.int16
    assert loaded.red.gs.nodata == 1
    np.testing.assert_allclose(loaded.gs.mask_and_scale().red[0, 0, :2], [0, np.nan])


def test_effective_nodata_follows_loaded_pixels(local_catalog):
    fill = -9999
    client, region, grid, options = local_catalog
    matched = client.search_items(StacQuery(collections=["local"]).set_region(region))

    loaded = load_dataset(matched, geobox=grid, dtype="float32", nodata=fill, **options)

    assert isinstance(loaded.red.data, da.Array)
    assert loaded.red.values[0, 0, 0] == np.float32(fill)
    assert loaded.red.attrs["_FillValue"] == np.float32(fill)
    assert "scale_factor" not in loaded.red.attrs
    assert "start_datetime" not in loaded
    assert "end_datetime" not in loaded
    assert loaded.gs.stac_collection is None
    prepared = loaded.gs.mask_and_scale()
    assert np.isnan(prepared.red.values[0, 0, 0])
    assert prepared.red.values[0, 1, 1] == 2000


@pytest.mark.parametrize("chunks", [None, {}])
def test_resampling_preserves_valid_zeros_and_converts_missing_pixels(
    observation, tmp_path, chunks
):
    item, raster = observation
    # Only the second file marks zero as missing.
    tagged = raster.gs.write_nodata(0).assign_coords(time=np.datetime64("2025-01-16"))
    path = gs.io.write_cog(tagged, tmp_path / "tagged.tif")
    second = next(create_file_items({"red": path}, collection="local"))

    grid = raster.gs.geobox
    shifted = GeoBox((3, 3), grid.transform * Affine.translation(0.25, 0.25), grid.crs)

    loaded = load_dataset(
        [item, second],
        geobox=shifted,
        chunks=chunks,
        dtype="float32",
        resampling="bilinear",
        nodata=-9999,
    )

    assert loaded.red.dtype == np.float32
    assert loaded.red.gs.nodata == -9999
    np.testing.assert_allclose(loaded.red[:, 0, :2], [[1.25, 2.25], [-9999, 2.25]])
    np.testing.assert_allclose(loaded.gs.mask_and_scale().red[:, 0, 0], [1.25, np.nan])


def test_native_properties_remain_data_variables_until_stamped(observation):
    item, raster = observation
    item.properties["platform"] = "test"

    loaded = load_dataset(
        [item],
        like=raster,
        chunks={},
        with_properties=["eo:cloud_cover", {"key": "platform", "dtype": "str"}],
    )

    assert set(loaded.data_vars) == {"red", "eo_cloud_cover", "platform"}
    assert loaded.eo_cloud_cover.dtype == np.float32
    assert loaded.platform.values.tolist() == ["test"]


def test_ingestion_decode_matches_deferred_cf_and_roundtrips(local_catalog, tmp_path):
    client, region, grid, options = local_catalog
    items = client.search_items(StacQuery(collections=["local"]).set_region(region))
    options = {
        **options,
        "chunks": {"x": 1, "y": 1},
        "dtype": "float32",
        "nodata": 0.1,
    }
    tasks = []
    with Callback(pretask=lambda *args: tasks.append(args[0])):
        raw = load_dataset(items, geobox=grid, stamps=[stamp_raster], **options)
        physical = raw.gs.mask_and_scale()

    assert not tasks
    assert isinstance(physical.red.data, da.Array)
    xr.testing.assert_identical(physical, xr.decode_cf(raw, decode_coords="all"))
    xr.testing.assert_identical(physical.coords.to_dataset(), raw.coords.to_dataset())
    assert physical.gs.geobox == grid
    assert np.isnan(physical.red.values[0, 0, 0])
    assert physical.red.values[0, 1, 1] == pytest.approx(0.2)
    assert physical.nir.values[0, 1, 1] == pytest.approx(1.1)

    path = tmp_path / "decoded.nc"
    physical.to_netcdf(path)
    with xr.open_dataset(path, decode_coords="all") as reopened:
        xr.testing.assert_allclose(reopened, physical)
        assert reopened.gs.geobox == grid
    with xr.open_dataset(path, decode_coords="all", mask_and_scale=False) as stored:
        np.testing.assert_array_equal(stored.red, raw.red)
        assert stored.red.dtype == raw.red.dtype


def test_band_positions_are_explicit_and_names_resolve_per_collection(tmp_path):
    series = build_raster(times=2)
    series["nir"] = xr.full_like(series.nir, 6000)

    image = series.gs.to_array().rename("image")
    (first,) = image.isel(time=0).gs.publish_items(tmp_path, id_template="first")
    (second,) = image.isel(time=1, band=[1, 0]).gs.publish_items(
        tmp_path, id_template="second"
    )

    positional = load_dataset([first, second], bands="image.1", chunks={})
    np.testing.assert_array_equal(positional["image.1"][:, 0, 0], [1000, 6000])

    first.collection_id = "one"
    second.collection_id = "two"
    named = load_dataset([first, second], bands="red", chunks={})
    np.testing.assert_array_equal(named.red[:, 0, 0], [1000, 1000])


def test_configured_alias_stamps_the_band_on_its_native_grid(local_catalog):
    client, region, _, _ = local_catalog
    items = client.search_items(StacQuery(collections=["local"]).set_region(region))
    items[0].properties["eo:cloud_cover"] = 24.0
    cfg = {
        "local": {
            "aliases": {"custom_red": ("reflectance", 1)},
        }
    }

    tree = stac.load_native(
        items,
        bands=["custom_red"],
        stac_cfg=cfg,
        with_properties=[{"key": "eo:cloud_cover", "name": "cloud"}],
        stamps=["raster", "properties"],
        chunks={},
    )

    loaded = tree["grid_0"].to_dataset()
    assert "with_properties" not in cfg
    assert loaded.gs.stac_coords == {"eo:cloud_cover": "cloud"}
    assert loaded.cloud.values.tolist() == [24.0]
    assert loaded.custom_red.gs.packing.scale_factor == 0.0001
    assert loaded.gs.mask_and_scale().custom_red.values[0, 1, 1] == pytest.approx(0.2)


def test_a_load_carries_its_collection_and_requested_properties(
    local_catalog,
) -> None:

    client, region, grid, options = local_catalog
    matched = client.search_items(StacQuery(collections=["local"]).set_region(region))
    first = matched[0]
    first.properties.update(platform="sentinel-2a", constellation="sentinel-2")
    second = first.clone()
    second.id = "second"
    second.properties["platform"] = "sentinel-2b"
    matched = [first, second]

    options["bands"] = ["red", "nir", "constellation"]
    loaded = load_dataset(
        matched,
        geobox=grid,
        with_properties=[
            {"key": "constellation", "dtype": "str"},
            {"key": "platform", "dtype": "str"},
        ],
        stamps=[stamp_collection, stamp_properties],
        **options,
    )

    assert loaded.gs.stac_collection.id == client.collection("local").id
    assert loaded.gs.stac_collection.license == client.collection("local").license
    # ODC loads only the property selected in bands, one value per fused step.
    assert loaded["constellation"].values.tolist() == ["sentinel-2,sentinel-2"]
    assert loaded.gs.stac_coords == {"constellation": "constellation"}
    assert "platform" not in loaded
    assert "title" not in loaded.attrs


def test_raster_stamp_uses_only_items_that_supply_the_band(observation, tmp_path):
    item, raster = observation
    other = item.clone()
    other.id = "swir-only"
    _add_coarse_asset(other, raster, tmp_path)
    del other.assets["red"]
    item.assets["red"].extra_fields.update(
        {"raster:scale": 0.01, "raster:offset": -0.1}
    )

    loaded = load_dataset([item, other], bands="red", like=raster, stamps=["raster"])

    assert loaded.gs.mask_and_scale().red.values[0, 1, 1] == pytest.approx(-0.05)


def test_raster_stamp_adds_agreed_metadata_without_replacing_loaded_values(
    local_catalog,
):
    client, region, grid, options = local_catalog
    first = client.search_items(StacQuery(collections=["local"]).set_region(region))[0]
    second = first.clone()
    second.id = "second"
    second.assets["reflectance"].extra_fields["raster:bands"][0]["unit"] = "m"

    items = [first, second]
    loaded = load_dataset(items, geobox=grid, **options)
    loaded.red.attrs["scale_factor"] = 0.01
    stamped = stamp_raster(loaded, items)

    assert "units" not in stamped.red.attrs
    assert stamped.nir.attrs["units"] == "1"
    assert stamped.red.gs.packing.scale_factor == 0.01
    assert stamped.red.gs.nodata == loaded.red.gs.nodata
    assert "units" not in loaded.nir.attrs


@pytest.mark.parametrize("field, value", [("scale", 0.0002), ("offset", -0.1)])
def test_load_rejects_incompatible_source_conversion(local_catalog, field, value):
    client, region, grid, _ = local_catalog
    first = client.search_items(StacQuery(collections=["local"]).set_region(region))[0]
    second = first.clone()
    second.id = "second"
    second.datetime = dt(2025, 1, 16, tzinfo=timezone.utc)
    second.assets["reflectance"].extra_fields["raster:bands"][0][field] = value

    with pytest.raises(ValueError, match="red.*incompatible source scale/offset"):
        load_dataset([first, second], geobox=grid, bands="red", stamps=[stamp_raster])

    # A conflict on red must not prevent loading the selected, uniform nir band.
    loaded = load_dataset(
        [first, second], geobox=grid, bands="nir", stamps=[stamp_raster]
    ).gs.mask_and_scale()
    np.testing.assert_allclose(loaded.nir.values[:, 1, 1], [1.1, 1.1])


def test_observations_to_prepared_index_to_reusable_dataset(local_catalog, tmp_path):
    client, region, grid, options = local_catalog
    matched = client.search_items(StacQuery(collections=["local"]).set_region(region))
    raw = load_dataset(matched, geobox=grid, stamps=[stamp_raster], **options)
    reflectance = raw.gs.mask_and_scale()
    derived = reflectance.assign(ndvi=ndvi(reflectance, nir="nir", red="red"))[["ndvi"]]
    composite = derived.median("time", keep_attrs=True)
    assert isinstance(composite.ndvi.data, da.Array)
    assert composite.gs.geobox == grid
    written = composite.gs.to_zarr(tmp_path / "ndvi.zarr")

    with open_raster(written, chunks={}) as reopened:
        assert isinstance(reopened.ndvi.data, da.Array)
        assert reopened.gs.geobox == grid
        assert np.isnan(reopened.ndvi.values[0, 0])
        assert reopened.ndvi.values[1, 1] == pytest.approx((1.1 - 0.2) / (1.1 + 0.2))
        assert "scale_factor" not in reopened.ndvi.attrs
    # Preparation leaves the reusable source configuration and packed input intact.
    assert raw.red.attrs["scale_factor"] == 0.0001
    assert raw.red.values[0, 1, 1] == 2000


def test_loaded_stac_metadata_is_interpretable_without_pixel_reads(local_catalog):
    client, region, grid, options = local_catalog
    matched = client.search_items(StacQuery(collections=["local"]).set_region(region))
    with Callback(
        pretask=lambda *_: pytest.fail("metadata inspection computed pixels")
    ):
        loaded = load_dataset(
            matched, geobox=grid, stamps=[stamp_raster, stamp_collection], **options
        )
        assert loaded.gs.spatial_dims == ("y", "x")
        assert loaded.gs.time_coordinate.name == "time"
        mappings = loaded.cf.grid_mappings
        assert len(mappings) == 1
        assert mappings[0].crs == grid.crs.proj
        assert loaded.red.gs.packing.scale_factor == 0.0001
        assert loaded.nir.gs.packing.scale_factor == 0.0002
        assert "nodata" not in loaded.red.attrs
        assert loaded.gs.stac_collection.id == client.collection("local").id


@pytest.mark.parametrize(
    "stamps",
    [
        ["properties", stamp_observation_period],
        [stamp_observation_period, "properties"],
    ],
)
def test_a_step_states_the_period_of_the_items_it_fuses(observation, tmp_path, stamps):
    item, raster = observation
    item.properties.update(
        start_datetime="2025-01-15T10:30:00Z", end_datetime="2025-01-15T10:30:40Z"
    )
    later = item.clone()
    later.id = "later"
    later.properties.update(
        start_datetime="2025-01-15T10:31:00+00:00",
        end_datetime="2025-01-15T10:31:40Z",
    )

    loaded = stac.load_dataset(
        [item, later],
        geobox=raster.gs.geobox,
        groupby="solar_day",
        chunks={},
        with_properties=[*PERIOD_REQUESTS, "eo:cloud_cover"],
        stamps=stamps,
    )

    assert loaded.gs.stac_coords == {"eo:cloud_cover": "eo_cloud_cover"}
    np.testing.assert_array_equal(
        loaded.start_datetime, [np.datetime64("2025-01-15T10:30:00", "ns")]
    )
    np.testing.assert_array_equal(
        loaded.end_datetime, [np.datetime64("2025-01-15T10:31:40", "ns")]
    )
    assert not loaded.data_vars.keys() & {"start_datetime", "end_datetime"}
    reopened = open_raster(loaded.gs.to_netcdf(tmp_path / "period.nc"))
    xr.testing.assert_equal(reopened.start_datetime, loaded.start_datetime)
    xr.testing.assert_equal(reopened.end_datetime, loaded.end_datetime)


def test_an_item_stating_only_datetime_spans_its_instant(observation):
    item, raster = observation

    loaded = stac.load_dataset(
        [item], geobox=raster.gs.geobox, chunks={}, stamps=[stamp_observation_period]
    )

    assert (loaded.start_datetime == loaded.time).all()
    assert (loaded.end_datetime == loaded.time).all()


def test_bands_group_by_crs_and_resolution_finest_first(observation, tmp_path):
    item, raster = observation
    coarse = _add_coarse_asset(item, raster, tmp_path)

    groups = gs.stac.group_native_bands(item)

    fine = raster.gs.geobox
    assert groups == (
        (fine.crs, fine.resolution, ["red"]),
        (coarse.gs.geobox.crs, coarse.gs.geobox.resolution, ["swir"]),
    )


def test_native_leaves_keep_the_same_observations_and_properties(observation, tmp_path):
    first, raster = observation
    _add_coarse_asset(first, raster, tmp_path)
    first.datetime = dt(2025, 1, 15, tzinfo=timezone.utc)
    second = first.clone()
    second.id = "second"
    second.datetime = dt(2025, 1, 16, tzinfo=timezone.utc)
    second.properties["eo:cloud_cover"] = 40.0

    with Callback(pretask=lambda *_: pytest.fail("loading computed pixels")):
        tree = stac.load_native(
            iter([first, second]),
            bands=["red", "swir"],
            with_properties=["eo:cloud_cover"],
            stamps=["properties"],
            chunks={},
        )

    assert tree.groups == ("/", "/grid_0", "/grid_1")
    for leaf in tree.leaves:
        dataset = leaf.to_dataset()
        assert dataset.gs.stac_coords == {"eo:cloud_cover": "eo_cloud_cover"}
        assert dataset.eo_cloud_cover.values.tolist() == [20.0, 40.0]


def test_native_load_mosaics_neighboring_tiles_at_the_same_resolution(
    observation, tmp_path
):
    west, raster = observation
    east_grid = raster.gs.geobox.translate_pix(4, 0)
    east_pixels = np.full((4, 4), 99, dtype="uint16")
    east_raster = build_dataset({"red": (("y", "x"), east_pixels)}, east_grid)
    path = gs.io.write_cog(east_raster, tmp_path / "east.tif")
    east = next(
        create_file_items({"red": path}, collection="local", datetime=west.datetime)
    )

    tree = stac.load_native([west, east], chunks={})

    (mosaic,) = tree.leaves
    np.testing.assert_array_equal(
        mosaic.red[0], np.hstack([raster.red.values, east_pixels])
    )


def test_each_native_grid_loads_lazily_without_resampling(observation, tmp_path):
    item, raster = observation
    coarse = _add_coarse_asset(item, raster, tmp_path)

    tree = stac.load_native([item], chunks={})

    fine_ds, coarse_ds = tree.leaves
    assert fine_ds.gs.geobox == raster.gs.geobox
    assert coarse_ds.gs.geobox == coarse.gs.geobox
    assert list(coarse_ds.data_vars) == ["swir"]
    assert isinstance(coarse_ds.swir.data, da.Array)
    np.testing.assert_array_equal(coarse_ds.swir.isel(time=0), coarse.swir)


def test_a_region_crops_each_native_grid_at_its_own_resolution(observation, tmp_path):
    item, raster = observation
    _add_coarse_asset(item, raster, tmp_path)
    region = raster.gs.geobox[:2, :2].extent.to_crs("EPSG:4326")

    tree = stac.load_native([item], chunks={}, geopolygon=region)

    resolutions = [leaf.gs.geobox.resolution.x for leaf in tree.leaves]
    assert resolutions == [10, 20]
