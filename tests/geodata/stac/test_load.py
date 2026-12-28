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
from odc.stac import RasterBandMetadata

from geosave.geodata import stac
from geosave.geodata.io.openers import open_raster, open_vector
from geosave.geodata.raster.xarray.features.multispectral import ndvi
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
    path = raster.gs.to_cog(tmp_path / "red.tif")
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
    path = coarse.gs.to_cog(tmp_path / "swir.tif")
    for key, asset in next(create_file_items({"swir": path})).assets.items():
        item.add_asset(key, asset)
    return coarse


def test_item_properties_load_as_odc_data_variables(observation):
    item, raster = observation
    item.properties["eo_cloud_cover"] = 91.0
    item.properties["platform"] = "test"
    other = item.clone()
    other.id = "second"
    other.properties["eo:cloud_cover"] = 40.0

    properties = [
        "eo:cloud_cover",
        {"key": "platform", "name": "sensor", "dtype": "str"},
        "unreported",
    ]
    loaded = stac.load_dataset(
        [item, other],
        geobox=raster.gs.geobox,
        groupby="time",
        chunks={},
        with_properties=properties,
    )

    assert isinstance(loaded.red.data, da.Array)
    assert loaded.gs.spatial_vars == ("red",)
    assert {"eo_cloud_cover", "sensor", "unreported"} <= set(loaded.coords)
    assert loaded.eo_cloud_cover.values.tolist() == [30.0]
    assert loaded.sensor.values.tolist() == ["test,test"]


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


def test_named_title_keeps_stac_calibration_and_spectrum(observation):
    item, raster = observation
    item.assets["red"].extra_fields["eo:bands"] = [
        {"name": "B04", "common_name": "red", "description": "Band 4"}
    ]
    item.assets["red"].extra_fields["raster:bands"] = [{"scale": 0.01, "offset": -0.1}]
    red = RasterBandMetadata(data_type="uint16", attrs={"long_name": "Red reflectance"})

    scene = stac.load_dataset(
        iter([item]), like=raster, stac_cfg={"assets": {"red": red}}, chunks={}
    )

    assert scene.red.attrs["long_name"] == "Red reflectance"
    assert scene.red.attrs["common_name"] == "red"
    assert scene.gs.geobox == raster.gs.geobox
    assert scene.gs.mask_and_scale().red[0, 1, 1].compute().item() == pytest.approx(
        -0.05
    )


@pytest.mark.parametrize("location", ["raster:bands", "asset", "bands"])
def test_load_respects_storage_metadata_without_modifying_items(observation, location):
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
        loaded = stac.load_dataset([item], like=raster, chunks={})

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
    path = pair.gs.to_cog(tmp_path / "reflectance.tif")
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
    )

    scene = tree["grid_0"].to_dataset()
    assert scene["reflectance.1"].gs.nodata == 0
    assert scene.nir.gs.nodata == 1
    assert scene.nir.attrs["scale_factor"] == 0.0002
    decoded = scene.gs.mask_and_scale()
    np.testing.assert_allclose(decoded["reflectance.1"][0, 0, :2], [np.nan, 0.0001])
    np.testing.assert_allclose(decoded.nir[0, 0, :2], [0, np.nan])


def test_geoparquet_preserves_asset_defaults_and_band_overrides(tmp_path):
    source = build_raster(times=1).isel(time=0)
    item = stac.StacItem.from_ds(source)
    href = source.gs.to_cog(tmp_path / "image.tif")
    asset = item.add_geotiff_asset("image", href, with_raster=False, with_eo=False)
    asset.extra_fields.update(
        {
            "data_type": "uint16",
            "raster:scale": 0.0001,
            "eo:center_wavelength": 0.665,
            "unit": "1",
            "bands": [
                {"name": "red"},
                {
                    "name": "nir",
                    "raster:scale": 0.0002,
                    "eo:center_wavelength": 0.842,
                    "unit": "percent",
                },
            ],
        }
    )

    path = stac.create_catalog([item]).stac.to_geoparquet(tmp_path / "catalog.parquet")
    rows = open_vector(path)
    for restored in (rows.iloc[0].stac.to_item(), rows.stac.to_items()[0]):
        scene = stac.load_dataset([restored], like=source, chunks={})
        red, nir = scene["image.1"], scene["image.2"]
        decoded = scene.gs.mask_and_scale()
        assert red.attrs["scale_factor"] == 0.0001
        assert red.gs.center_wavelength == 0.665
        assert red.attrs["units"] == "1"
        assert decoded["image.1"][0, 0, 0].compute().item() == pytest.approx(0.1)
        assert nir.attrs["scale_factor"] == 0.0002
        assert nir.gs.center_wavelength == 0.842
        assert nir.attrs["units"] == "percent"


def test_load_rejects_duplicate_class_ids(observation):
    item, raster = observation
    band = item.assets["red"].extra_fields["raster:bands"][0]
    band["classification:classes"] = [
        {"value": 1, "name": "land", "color_hint": "FF0000"},
        {"value": 1, "name": "water"},
    ]

    with pytest.raises(ValueError, match="Class IDs must be unique"):
        stac.load_dataset([item], like=raster, chunks={})


def test_wavelength_stack_leaves_per_band_calibration_unset(local_catalog):
    client, region, grid, _ = local_catalog
    items = client.search_items(StacQuery(collections=["local"]).set_region(region))
    cfg = {
        "local": {
            "assets": {"reflectance": {"dims": ["wavelength", "y", "x"]}},
            "coords": {"wavelength": [665, 842]},
        }
    }

    scene = stac.load_dataset(items, geobox=grid, stac_cfg=cfg, chunks={})

    # Red and NIR have different scales. Neither describes the whole stack.
    assert scene.reflectance.dims == ("time", "wavelength", "y", "x")
    assert scene.reflectance.gs.common_name is None
    assert "scale_factor" not in scene.reflectance.attrs


def test_named_asset_config_overrides_stac_storage(observation):
    item, raster = observation
    fields = item.assets["red"].extra_fields
    del fields["raster:bands"]
    fields.update(data_type="uint16", nodata=0)
    cfg = {"local": {"assets": {"red": {"data_type": "int16", "nodata": 1}}}}
    original = deepcopy(cfg)

    loaded = stac.load_dataset([item], like=raster, stac_cfg=cfg)

    assert cfg == original
    assert loaded.red.dtype == np.int16
    assert loaded.red.gs.nodata == 1
    np.testing.assert_allclose(loaded.gs.mask_and_scale().red[0, 0, :2], [0, np.nan])


def test_effective_nodata_follows_loaded_pixels(local_catalog):
    fill = -9999
    client, region, grid, options = local_catalog
    matched = client.search_items(StacQuery(collections=["local"]).set_region(region))

    loaded = stac.load_dataset(
        matched, geobox=grid, dtype="float32", nodata=fill, **options
    )

    assert isinstance(loaded.red.data, da.Array)
    assert loaded.red.values[0, 0, 0] == np.float32(fill)
    assert loaded.red.attrs["_FillValue"] == np.float32(fill)
    assert loaded.red.values[0, 1, 1] == 2000

    prepared = loaded.gs.mask_and_scale()
    assert np.isnan(prepared.red.values[0, 0, 0])
    assert prepared.red.values[0, 1, 1] == pytest.approx(0.2)


@pytest.mark.parametrize("chunks", [None, {}])
def test_resampling_preserves_valid_zeros_and_converts_missing_pixels(
    observation, tmp_path, chunks
):
    item, raster = observation
    # Only the second file marks zero as missing.
    tagged = raster.assign_coords(time=np.datetime64("2025-01-16"))
    tagged["red"].gs.nodata = 0
    path = tagged.gs.to_cog(tmp_path / "tagged.tif")
    second = next(create_file_items({"red": path}, collection="local"))

    grid = raster.gs.geobox
    shifted = GeoBox((3, 3), grid.transform * Affine.translation(0.25, 0.25), grid.crs)

    loaded = stac.load_dataset(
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


def test_loaded_bands_decode_lazily_and_round_trip_through_netcdf(
    local_catalog, tmp_path
):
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
        raw = stac.load_dataset(items, geobox=grid, **options)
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

    image = series.to_dataarray("band")
    first_image = image.isel(time=0)
    second_image = image.isel(time=1, band=[1, 0])

    first = stac.StacItem.from_da(
        first_image, format_id="first", key="image", save_to=tmp_path
    )
    second = stac.StacItem.from_da(
        second_image, format_id="second", key="image", save_to=tmp_path
    )

    positional = stac.load_dataset([first, second], bands="image.1", chunks={})
    np.testing.assert_array_equal(positional["image.1"][:, 0, 0], [1000, 6000])

    first.collection_id = "one"
    second.collection_id = "two"
    named = stac.load_dataset([first, second], bands="red", chunks={})
    np.testing.assert_array_equal(named.red[:, 0, 0], [1000, 1000])


def test_native_load_keeps_band_and_property_aliases(local_catalog):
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
        chunks={},
    )

    loaded = tree["grid_0"].to_dataset()
    assert list(loaded.data_vars) == ["custom_red"]
    assert loaded.cloud.values.tolist() == [24.0]
    assert loaded.custom_red.attrs["scale_factor"] == 0.0001
    assert loaded.gs.mask_and_scale().custom_red.values[0, 1, 1] == pytest.approx(0.2)


def test_load_keeps_only_the_item_properties_selected_in_bands(local_catalog):
    client, region, grid, options = local_catalog
    matched = client.search_items(StacQuery(collections=["local"]).set_region(region))
    first = matched[0]
    first.properties.update(platform="sentinel-2a", constellation="sentinel-2")
    second = first.clone()
    second.id = "second"
    second.properties["platform"] = "sentinel-2b"
    matched = [first, second]

    options["bands"] = ["red", "nir", "constellation"]
    properties = [
        {"key": "constellation", "dtype": "str"},
        {"key": "platform", "dtype": "str"},
    ]
    loaded = stac.load_dataset(
        matched,
        geobox=grid,
        with_properties=properties,
        **options,
    )

    # ODC loads only the property selected in bands, one value per fused step.
    assert loaded["constellation"].values.tolist() == ["sentinel-2,sentinel-2"]
    assert "platform" not in loaded
    assert "title" not in loaded.attrs


def test_calibration_uses_only_items_that_supply_the_band(observation, tmp_path):
    item, raster = observation
    other = item.clone()
    other.id = "swir-only"
    _add_coarse_asset(other, raster, tmp_path)
    del other.assets["red"]
    item.assets["red"].extra_fields.update(
        {"raster:scale": 0.01, "raster:offset": -0.1}
    )

    loaded = stac.load_dataset([item, other], bands="red", like=raster)

    assert loaded.gs.mask_and_scale().red.values[0, 1, 1] == pytest.approx(-0.05)


def test_loaded_bands_keep_only_agreed_units(local_catalog):
    client, region, grid, options = local_catalog
    first = client.search_items(StacQuery(collections=["local"]).set_region(region))[0]
    second = first.clone()
    second.id = "second"
    second.assets["reflectance"].extra_fields["raster:bands"][0]["unit"] = "m"

    loaded = stac.load_dataset([first, second], geobox=grid, **options)

    assert "units" not in loaded.red.attrs
    assert loaded.nir.attrs["units"] == "1"


@pytest.mark.parametrize("field, value", [("scale", 0.0002), ("offset", -0.1)])
def test_load_rejects_incompatible_scales_or_offsets(local_catalog, field, value):
    client, region, grid, _ = local_catalog
    first = client.search_items(StacQuery(collections=["local"]).set_region(region))[0]
    second = first.clone()
    second.id = "second"
    second.datetime = dt(2025, 1, 16, tzinfo=timezone.utc)
    second.assets["reflectance"].extra_fields["raster:bands"][0][field] = value

    with pytest.raises(ValueError, match="red.*incompatible scale/offset"):
        stac.load_dataset([first, second], geobox=grid, bands="red")

    # A conflict on red must not prevent loading the selected, uniform nir band.
    loaded = stac.load_dataset([first, second], geobox=grid, bands="nir")
    np.testing.assert_allclose(loaded.gs.mask_and_scale().nir[:, 1, 1], [1.1, 1.1])


def test_observations_to_prepared_index_to_reusable_dataset(local_catalog, tmp_path):
    client, region, grid, options = local_catalog
    matched = client.search_items(StacQuery(collections=["local"]).set_region(region))
    raw = stac.load_dataset(matched, geobox=grid, **options)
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
        loaded = stac.load_dataset(matched, geobox=grid, **options)
        assert loaded.gs.spatial_dims == ("y", "x")
        assert loaded.time.dims == ("time",)
        mappings = loaded.cf.grid_mappings
        assert len(mappings) == 1
        assert mappings[0].crs == grid.crs.proj
        assert loaded.red.attrs["scale_factor"] == 0.0001
        assert loaded.nir.attrs["scale_factor"] == 0.0002
        assert "nodata" not in loaded.red.attrs


def test_bands_group_by_crs_and_resolution_finest_first(observation, tmp_path):
    item, raster = observation
    coarse = _add_coarse_asset(item, raster, tmp_path)

    groups = stac.group_native_bands(item)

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
            chunks={},
        )

    assert tree.groups == ("/", "/grid_0", "/grid_1")
    for leaf in tree.leaves:
        dataset = leaf.to_dataset()
        assert dataset.eo_cloud_cover.dims == ("time",)
        assert dataset.eo_cloud_cover.values.tolist() == [20.0, 40.0]


def test_native_load_mosaics_neighboring_tiles_at_the_same_resolution(
    observation, tmp_path
):
    west, raster = observation
    east_grid = raster.gs.geobox.translate_pix(4, 0)
    east_pixels = np.full((4, 4), 99, dtype="uint16")
    east_raster = build_dataset({"red": (("y", "x"), east_pixels)}, east_grid)
    path = east_raster.gs.to_cog(tmp_path / "east.tif")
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

    fine_ds, coarse_ds = (leaf.to_dataset() for leaf in tree.leaves)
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

    resolutions = [leaf.to_dataset().gs.geobox.resolution.x for leaf in tree.leaves]
    assert resolutions == [10, 20]
