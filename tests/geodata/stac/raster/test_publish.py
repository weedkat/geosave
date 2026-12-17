"""A region and its rasters state a native STAC Item."""

from datetime import UTC, datetime
from types import MappingProxyType

import dask.config
import numpy as np
import pystac
import pytest
import rasterio
import xarray as xr
from odc.geo.xr import xr_coords

import geosave as gs
from geosave.errors import RasterValidationError
from geosave.geodata import stac
from geosave.geodata.raster import attrs
from geosave.geodata.io.openers import open_raster
from tests.geodata.conftest import _refuse, build_raster, create_test_collection


def test_published_items_keep_grouped_bands_and_metadata_through_the_catalog(
    bucket,
):
    series = build_raster(times=2)
    created = datetime.fromisoformat("2025-06-01T12:30:00.123456+07:00")
    updated = np.datetime64("2025-06-02T05:30:00.123456000", "ns")
    series = series.assign_coords(
        created=((), created, {"stac_property": "created"}),
        updated=((), updated, {"stac_property": "updated"}),
    )

    image = series.gs.to_array().rename("image")
    items = image.gs.publish_items(
        bucket,
        id_template="image-{start:%Y%m%d}",
        cog_options=gs.io.COGWriteOptions(compress="DEFLATE", level=4),
    )

    catalog = gs.stac.create_catalog(items)
    path = catalog.stac.to_geoparquet(f"{bucket}/catalog.parquet")
    saved = gs.open_vector(path)
    assert (
        saved.id.tolist() == catalog.id.tolist() == ["image-20250601", "image-20250602"]
    )
    first = saved.iloc[0].stac.to_item()
    for item in (first, saved.stac.to_items()[0]):
        assert datetime.fromisoformat(item.properties["created"]) == created
        assert datetime.fromisoformat(item.properties["updated"]) == datetime(
            2025, 6, 2, 5, 30, 0, 123456, tzinfo=UTC
        )

    with open_raster(first.assets["image"].href) as image:
        for name in ("red", "nir"):
            np.testing.assert_array_equal(image[name], series[name].isel(time=0))


def test_publish_rejects_a_legend_the_file_cannot_store(tmp_path):
    labels = build_raster(times=1)[["red"]].rename(red="label").chunk()
    labels = labels.gs.write_flags({0: "bg", 300: "palm"})
    labels.label.encoding["dtype"] = "uint8"

    with dask.config.set(scheduler=_refuse), pytest.raises(ValueError, match="uint8"):
        labels.gs.publish_items(tmp_path)

    assert not list(tmp_path.iterdir())


def build_grid(shape, names, dtype):
    """Build two dated observations of `names` over one 40 m extent."""
    import numpy as np
    from odc.geo.geobox import GeoBox
    from odc.geo.xr import xr_coords

    geobox = GeoBox.from_bbox(
        (500_000.0, 9_000_000.0, 500_040.0, 9_000_040.0),
        crs="EPSG:32749",
        shape=shape,
        tight=True,
    )
    coords = dict(xr_coords(geobox, always_yx=True))
    coords["time"] = xr.DataArray(
        np.array(["2025-06-01", "2025-06-02"], "datetime64[ns]"), dims="time"
    )
    block = np.arange(2 * shape[0] * shape[1], dtype=dtype).reshape(2, *shape) + 1
    variables = {}
    for name in names:
        variables[name] = (("time", "y", "x"), block, {"_FillValue": 0})
    raster = xr.Dataset(variables, coords=coords).chunk({"time": 1})
    raster = raster.assign_coords(
        cloud=("time", [24.001125, 40.0], {"stac_property": "eo:cloud_cover"}),
        platform=((), "sentinel-2b", {"stac_property": "platform"}),
    )
    collection = create_test_collection("optical", description="Optical")
    return attrs.stamp_attrs(
        raster, attrs.StacCollection(collection=collection.to_dict())
    )


def build_two_grids():
    """Stage `red`/`nir` at 10 m and `scl` at 20 m over one extent and two dates."""
    fine = build_grid((4, 4), ["red", "nir"], "uint16")
    for name in fine.data_vars:
        fine[name].attrs.update(scale_factor=0.0001, add_offset=0.0)
    coarse = build_grid((2, 2), ["scl"], "uint8")
    return fine, coarse


def publish_two_grids(root):
    fine, coarse = build_two_grids()
    image = fine.gs.to_array().to_dataset(name="reflectance")
    tree = xr.DataTree.from_dict({"image": image, "scl": coarse})
    items = tree.gs.publish_items(root)
    for item in items:
        item.set_collection(fine.gs.stac_collection)
    return items, fine, coarse


@pytest.mark.parametrize("conflict", ["timeline", "period", "property"])
def test_tree_publication_requires_the_same_observations_before_writing(
    tmp_path, conflict
):
    image, scl = build_two_grids()
    if conflict == "timeline":
        scl = scl.isel(time=[1, 0])
    elif conflict == "period":
        scl = scl.gs.write_time_bounds("D")
    else:
        scl = scl.assign_coords(cloud=scl.cloud.copy(data=[24.001125, 35.0]))

    tree = xr.DataTree.from_dict({"image": image, "scl": scl})

    with (
        dask.config.set(scheduler=_refuse),
        pytest.raises(ValueError, match=conflict),
    ):
        tree.gs.publish_items(tmp_path)

    assert not list(tmp_path.iterdir())


def test_publish_and_load_multiband_image_and_classification_on_native_grids(tmp_path):
    fine, coarse = build_two_grids()
    image = fine.isel(time=0)
    image["red"] = image.red.gs.write_spectral("red", center_wavelength=0.665)
    # A reader can mirror the stored dtype and fill in one band's encoding.
    image.red.encoding.update(dtype="uint16", _FillValue=0)

    scl = coarse.isel(time=0)
    scl.scl.attrs.update(flag_values=[1, 2], flag_meanings="land water")
    (result,) = gs.stac.raster.publish_items(
        {"image": image.gs.to_array(), "scl": scl.scl},
        tmp_path,
        cog_options=MappingProxyType({"compress": "DEFLATE"}),
    )

    assert isinstance(result, pystac.Item)
    with rasterio.open(result.assets["image"].href) as stored:
        assert stored.compression.name == "deflate"
    assert list(result.assets) == ["image", "scl"]
    assert [
        band["name"] for band in result.assets["image"].extra_fields["eo:bands"]
    ] == ["red", "nir"]
    classes = result.assets["scl"].extra_fields["raster:bands"][0][
        "classification:classes"
    ]
    assert [entry["name"] for entry in classes] == ["land", "water"]
    for key, source in {"image": image, "scl": scl}.items():
        restored = open_raster(result.assets[key].href, mask_and_scale=False)
        assert restored.gs.geobox == source.gs.geobox
        for name in source.data_vars:
            np.testing.assert_array_equal(
                restored[name].values.squeeze(), source[name].values
            )
            assert restored[name].dtype == source[name].dtype

    tree = stac.load_native(
        [result], chunks={}, stamps=["eo", "raster", "classification"]
    )
    reflectance, labels = tree.leaves
    assert reflectance.red.gs.spectral == image.red.gs.spectral
    assert reflectance.red.gs.packing == image.red.gs.packing
    assert labels.scl.gs.flags == scl.scl.gs.flags


def test_published_strip_keeps_the_selected_pixel_centers(tmp_path):
    source = build_grid((4, 8), ["red"], "uint16")
    strip = source.isel(time=0, y=slice(1, 2), x=slice(1, None, 2))

    (item,) = strip.gs.publish_items(tmp_path, id_template="strip")
    asset = item.assets["red"]

    with rasterio.open(asset.href) as image:
        assert list(image.transform[:6]) == asset.extra_fields["proj:transform"]
        np.testing.assert_array_equal(image.read(1), strip.red.values)
        np.testing.assert_allclose(
            [image.xy(0, i)[0] for i in range(image.width)], strip.x.values, rtol=0
        )


@pytest.mark.parametrize("angle", [30, 90])
def test_rotated_cog_selection_keeps_its_footprint_through_publication(tmp_path, angle):
    source = build_grid((4, 8), ["red"], "uint16").isel(time=0)
    grid = source.gs.geobox.rotate(angle)
    source = source.assign_coords(xr_coords(grid))
    path = tmp_path / "source.tif"
    source.gs.to_cog(path)

    with gs.open_raster(path) as scene:
        with dask.config.set(scheduler=_refuse):
            window = scene.isel(y=slice(1, 3), x=slice(2, 6))
            assert window.gs.geobox == grid[1:3, 2:6]

            strip = window.isel(x=slice(1, 2))
            expected = grid[1:3, 3:4]
            assert strip.gs.geobox == expected

        (item,) = strip.gs.publish_items(tmp_path, id_template="strip")

    asset = item.assets["red"]
    np.testing.assert_allclose(
        asset.extra_fields["proj:transform"], expected.transform[:6]
    )
    assert item.bbox == pytest.approx(
        list(expected.extent.to_crs("EPSG:4326").boundingbox)
    )

    with rasterio.open(asset.href) as image:
        np.testing.assert_allclose(image.transform, expected.transform)
        np.testing.assert_array_equal(image.read(1), source.red.values[1:3, 3:4])


@pytest.mark.parametrize("angle", [0, 30])
def test_irregular_pixel_centers_cannot_describe_an_asset(tmp_path, angle):
    source = build_grid((4, 8), ["red"], "uint16").isel(time=0)
    source = source.assign_coords(xr_coords(source.gs.geobox.rotate(angle)))

    # The first step and the mean step agree despite a gap in the interior.
    irregular = source.isel(x=[0, 2, 3, 6])

    with (
        dask.config.set(scheduler=_refuse),
        pytest.raises(RasterValidationError, match="x"),
    ):
        irregular.gs.publish_items(tmp_path)

    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "invalid",
    [
        "timeless",
        "dimension",
        "time",
        "encoding",
        "dtype",
        "unsupported",
        "meaning",
        "nodata",
        "unsigned",
    ],
)
def test_publish_preflights_all_assets_without_pixels_or_files(tmp_path, invalid):
    valid = build_raster(times=1).isel(time=0).chunk()
    other = valid.copy(deep=True)
    if invalid == "timeless":
        other = other.drop_vars("time")
    elif invalid == "dimension":
        other = other.expand_dims(time=[valid.time.values])
    elif invalid == "time":
        other = other.assign_coords(time=np.datetime64("2030-01-01"))
    elif invalid == "encoding":
        other.red.encoding["scale_factor"] = 0.1
    elif invalid == "dtype":
        other["red"] = other.red.astype("float32")
    elif invalid == "unsupported":
        other = other.astype("bool")
    elif invalid == "meaning":
        other.red.attrs["units"] = "m"
        other.nir.attrs["units"] = "K"
    elif invalid == "nodata":
        for variable in other.data_vars.values():
            variable.attrs.update(_FillValue=0, missing_value=65535)
    elif invalid == "unsigned":
        for variable in other.data_vars.values():
            variable.attrs["_Unsigned"] = "false"
    tree = xr.DataTree.from_dict({"good": valid, "bad": other})

    with dask.config.set(scheduler=_refuse), pytest.raises(ValueError):
        tree.gs.publish_items(tmp_path)
    assert not list(tmp_path.rglob("*.tif"))


def test_split_repeated_labels_publishes_distinct_explicit_items(tmp_path):
    source = build_raster(times=2).chunk()
    source = source.assign_coords(time=source.time.isel(time=[0, 0]).values)
    slices = source.gs.to_tree("s2")["s2"].gs.split(
        dim="time", names=["first", "second"]
    )
    items = []
    for key, leaf in slices["time"].children.items():
        partition = leaf.gs.group({"image": ["red"], "nir": ["nir"]})
        items.extend(
            partition.gs.publish_items(tmp_path, id_template=f"acquisition-{key}")
        )

    assert [item.id for item in items] == ["acquisition-first", "acquisition-second"]
    assert items[0].datetime == items[1].datetime


def test_publish_refuses_existing_destination_before_any_new_write(tmp_path):
    source = build_raster(times=1).isel(time=0)
    gs.stac.raster.publish_items({"old": source.red}, tmp_path, id_template="scene")
    with pytest.raises(FileExistsError):
        gs.stac.raster.publish_items(
            {"new": source.nir, "old": source.red}, tmp_path, id_template="scene"
        )
    assert not (tmp_path / "scene/new.tif").exists()


def test_publication_cannot_defer_writes_through_creation_options(tmp_path):
    source = build_raster(times=2).chunk()
    with dask.config.set(scheduler=_refuse), pytest.raises(ValueError, match="compute"):
        source.gs.publish_items(tmp_path, cog_options={"compute": False})
    assert not list(tmp_path.iterdir())


def test_publish_rejects_incompatible_missing_value_recipes(tmp_path):
    source = build_raster(times=1).isel(time=0).astype("float32").chunk()
    source.red.encoding = {"dtype": "uint16", "scale_factor": 0.1, "missing_value": 99}
    source.nir.encoding = {"dtype": "uint16", "scale_factor": 0.1, "missing_value": 98}
    with (
        dask.config.set(scheduler=_refuse),
        pytest.raises(ValueError, match="encoding"),
    ):
        source.gs.to_tree("image").gs.publish_items(tmp_path)
    assert not list(tmp_path.rglob("*.tif"))


@pytest.mark.parametrize("missing", ["_FillValue", "missing_value"])
def test_publish_decoded_pixels_describes_actual_encoded_cog(tmp_path, missing):
    import rasterio

    packed = build_raster(times=1, packed=True).isel(time=0)
    for variable in packed.data_vars.values():
        variable.attrs[missing] = variable.attrs.pop("_FillValue")
        variable.attrs["valid_range"] = np.array([1, 3000], dtype="uint16")
        variable.attrs["add_offset"] = np.float32(-0.1)

    decoded = packed.gs.mask_and_scale().chunk()
    # Global attrs cannot reapply the original packing to decoded measurements.
    decoded.attrs.update(packed.red.attrs)

    (result,) = decoded.gs.to_tree("image").gs.publish_items(tmp_path)
    asset = result.assets["image"]

    with rasterio.open(asset.href) as stored:
        for index, key in enumerate(packed.data_vars):
            band = asset.extra_fields["raster:bands"][index]
            assert stored.dtypes[index] == band["data_type"] == "uint16"
            assert band["scale"] == 0.0001
            assert band["offset"] == -0.1
            assert stored.scales[index] == pytest.approx(band["scale"])
            assert stored.offsets[index] == pytest.approx(band["offset"])
            assert stored.nodatavals[index] == band["nodata"] == 0
            np.testing.assert_array_equal(stored.read(index + 1), packed[key].values)

    with open_raster(asset.href) as restored:
        assert restored.red.attrs["_FillValue"].dtype == packed.red.dtype
        np.testing.assert_array_equal(restored.red.attrs["valid_range"], [1, 3000])
        assert restored.red.gs.mask(restored.red > 0).dtype == packed.red.dtype


def test_publish_period_without_a_time_label(tmp_path):
    source = (
        build_raster(times=1).gs.write_time_bounds("D").isel(time=0).drop_vars("time")
    )
    (item,) = source.gs.publish_items(tmp_path)
    assert item.datetime is None
    assert item.properties["start_datetime"] == "2025-06-01T00:00:00Z"

    with open_raster(item.assets["red"].href) as restored:
        assert "time" not in restored.coords
        assert restored.gs.timespan == source.gs.timespan
