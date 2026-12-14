from __future__ import annotations

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from dask.callbacks import Callback

from geosave.geodata.raster import attrs
from geosave.geodata.io.openers import open_raster
from geosave.geodata.raster.context.spatial import (
    read_centroid,
    read_epsg_code,
    read_transform,
)
from tests.conftest import build_dataset
from tests.geodata.conftest import build_raster, geobox
from tests.geodata.raster.conftest import optical

UTM = "EPSG:32633"


def test_to_tree_keeps_group_metadata_and_lazy_variable_identity():
    source = build_raster(times=2).chunk()
    source.attrs = {"title": "Observation", "rgb": ["red", "nir", "red"]}
    source.red.attrs["units"] = "1"
    source.red.encoding["dtype"] = "uint16"
    before = source.copy(deep=False)

    with Callback(pretask=lambda *_: pytest.fail("grouping read pixels")):
        tree = source.gs.to_tree(name="s2", groups={"image": ["nir"], "red": ["red"]})
        plain = source.gs.to_tree()

    assert list(tree.children) == ["s2"]
    assert list(tree["s2"].children) == ["image", "red"]
    assert tree["s2"].attrs == source.attrs
    assert not tree["s2"].data_vars
    assert not tree["s2"].coords
    assert tree["s2/image"].attrs == {}
    assert tree["s2/red"]["red"].data is source.red.data
    xr.testing.assert_identical(tree["s2/red"].gs.to_dataset(), source[["red"]])
    assert tree["s2/red"]["red"].encoding == source.red.encoding
    xr.testing.assert_identical(plain["ds"].gs.to_dataset(), source)
    xr.testing.assert_identical(source, before)


@pytest.mark.parametrize(
    "groups,message",
    [
        ({}, "missing"),
        ({"image": ["red"]}, "missing"),
        ({"image": ["red", "nir"], "mask": ["red"]}, "more than once"),
        ({"image": ["red", "red", "nir"]}, "more than once"),
        ({"image": ["missing"]}, "Unknown variable"),
        ({"image": []}, "nonempty"),
        ({"image": "red"}, "variable-name list"),
        ({"nested/image": ["red", "nir"]}, "child name"),
    ],
)
def test_to_tree_requires_an_exclusive_complete_partition(groups, message):
    source = build_raster().chunk()

    with Callback(pretask=lambda *_: pytest.fail("validation read pixels")):
        with pytest.raises(ValueError, match=message):
            source.gs.to_tree(groups=groups)


@pytest.mark.parametrize("name", ["", ".", "..", "nested/image"])
def test_to_tree_requires_one_source_node_name(name):
    with pytest.raises(ValueError, match="child name"):
        build_raster().gs.to_tree(name)


def test_to_tree_preserves_auxiliary_coordinates_and_references():
    source = build_raster(times=2).chunk()
    starts = source.time.values
    bounds = np.stack([starts, starts + np.timedelta64(1, "D")], axis=1)
    source = source.assign_coords(time_bounds=(("time", "bounds"), bounds))
    source.time.attrs["bounds"] = "time_bounds"
    source.time_bounds.encoding["dtype"] = "int64"

    with Callback(pretask=lambda *_: pytest.fail("grouping read pixels")):
        tree = source.gs.to_tree(groups={"nir": ["nir"], "red": ["red"]})
        raster = tree["ds"].gs.merge().gs.to_dataset()

    assert list(raster.data_vars) == ["nir", "red"]
    xr.testing.assert_identical(raster, source)
    assert raster.time_bounds.encoding == source.time_bounds.encoding
    assert raster.red.data is source.red.data


def test_to_array_keeps_what_every_band_states_alike() -> None:
    box = geobox()
    built = build_dataset(
        {
            "B04": (("y", "x"), np.zeros(box.shape, "uint16")),
            "B03": (("y", "x"), np.zeros(box.shape, "uint16")),
        },
        box,
    ).gs.write_packing(attrs.CFPacking(scale_factor=1e-4))
    built = built.assign(
        B04=built.B04.assign_attrs(long_name="red"),
        B03=built.B03.assign_attrs(long_name="green"),
    )

    stacked = built.gs.to_array()

    assert stacked.band.values.tolist() == ["B04", "B03"]
    assert stacked.name is None
    assert stacked.gs.packing.scale_factor == pytest.approx(1e-4)
    assert stacked.gs.packing.add_offset == 0
    assert "long_name" not in stacked.attrs


def test_band_attrs_cannot_replace_the_selected_stacking_axis():
    source = build_raster().chunk()
    source.red.attrs["channel"] = "1"

    with Callback(pretask=lambda *_: pytest.fail("stacking read pixels")):
        with pytest.raises(ValueError, match="attribute 'channel'.*coordinate"):
            source.gs.to_array(dim="channel")


@pytest.mark.parametrize(
    "left,right",
    [
        ({}, {"scale_factor": 0.1}),
        ({}, {"_FillValue": 255}),
        ({"scale_factor": np.float32(0.5)}, {"scale_factor": 0.500000029}),
        ({"add_offset": np.float32(0.5)}, {"add_offset": 0.5}),
        ({"units": "K"}, {"units": "m"}),
        (
            {"flag_values": [0, 1], "flag_meanings": "water land"},
            {"flag_values": [1, 2], "flag_meanings": "water land"},
        ),
    ],
    ids=["scale", "fill", "rounded-scale", "offset-precision", "units", "class-ids"],
)
def test_stacking_rejects_different_pixel_meaning_before_reading(left, right):
    source = build_raster().chunk()
    source.red.attrs.update(left)
    source.nir.attrs.update(right)

    with Callback(pretask=lambda *_: pytest.fail("validation read pixels")):
        with pytest.raises(ValueError, match="different.*(packing|flags|units)"):
            source.gs.to_array()


def test_nodata_reads_back_what_was_written() -> None:
    box = geobox()
    pixels = np.zeros(box.shape, "uint16")
    built = build_dataset(
        {"red": (("y", "x"), pixels), "nir": (("y", "x"), pixels)},
        box,
    ).gs.write_nodata(0, target=["red"])

    assert built.red.gs.nodata == 0
    assert built.nir.gs.nodata is None


def _label_raster() -> xr.Dataset:
    box = geobox()
    class_ids = np.zeros(box.shape, "uint8")
    return build_dataset(
        {"label": (("y", "x"), class_ids), "other": (("y", "x"), class_ids)}, box
    )


CLASS_MAP = {0: "water", 1: "trees"}
COLOR_MAP = {0: "#419bdf", 1: "#397d49"}


def test_write_legend_names_and_colours_each_class() -> None:
    labelled = _label_raster().gs.write_flags(
        class_map=CLASS_MAP, color_map=COLOR_MAP, target=["label"]
    )

    legend = labelled.label.gs.flags
    assert legend.class_map == CLASS_MAP
    assert legend.color_hints == ["419BDF", "397D49"]
    assert labelled.other.gs.flags is None


@pytest.mark.parametrize(
    "method,value",
    [
        ("write_nodata", 255),
        ("write_flags", CLASS_MAP),
        ("write_packing", attrs.CFPacking(scale_factor=0.1)),
        ("write_spectral", "red"),
    ],
)
def test_metadata_target_rejects_a_bare_name_without_reading(method, value):
    source = _label_raster().chunk()
    with Callback(pretask=lambda *_: pytest.fail("metadata selection read pixels")):
        with pytest.raises(TypeError, match=r"target=\['label'\]"):
            getattr(source.gs, method)(value, target="label")


def test_empty_metadata_target_leaves_every_variable_unchanged():
    source = _label_raster()
    written = source.gs.write_nodata(255, target=[])

    xr.testing.assert_identical(written, source)


def _bands() -> xr.Dataset:
    band = (("y", "x"), np.zeros((2, 2), dtype="uint16"))
    return xr.Dataset({"red": band, "green": band, "nir": band}, coords={"y": [0, 1]})


def test_a_write_without_target_reaches_every_data_variable() -> None:
    written = _bands().gs.write_nodata(0)

    assert [written[name].gs.nodata for name in ("red", "green", "nir")] == [0, 0, 0]


def test_a_write_reaches_only_the_variables_it_targets() -> None:
    written = _bands().gs.write_nodata(0, target=["nir", "red"])

    assert written["green"].gs.nodata is None
    assert written["nir"].gs.nodata == written["red"].gs.nodata == 0


def test_a_target_that_is_not_a_data_variable_is_refused() -> None:
    with pytest.raises(KeyError, match="blue"):
        _bands().gs.write_nodata(0, target=["blue"])


def test_write_acdd_replaces_every_acdd_key_on_the_root() -> None:
    from geosave.geodata.raster.attrs import ACDD

    ds = xr.Dataset(attrs={"title": "stale", "license": "CC0", "history": "kept"})

    written = ds.gs.write_acdd(ACDD(title="Forest"))

    assert written.attrs == {"history": "kept", "title": "Forest"}
    assert written.gs.acdd == ACDD(title="Forest")


def test_to_numpy_preserves_channel_order_after_the_leading_axes() -> None:
    stacked = optical(times=3)[["B08", "B04"]].gs.to_numpy()

    assert stacked.shape == (3, 2, 8, 8)
    assert stacked.dtype == np.dtype("uint16")
    assert stacked[0, :, 0, 0].tolist() == [8, 4]


def test_stacking_requires_explicit_broadcast_for_static_channels() -> None:
    source = optical()
    # A static band of the same pixel meaning, such as a reference image.
    mixed = source.assign(static=source.B04.isel(time=0, drop=True))

    with pytest.raises(ValueError, match="dimensions"):
        mixed.gs.to_numpy()
    stacked = mixed.broadcast_like(source).gs.to_numpy()
    assert stacked.shape == (2, len(mixed.data_vars), 8, 8)


def test_stacking_requires_explicit_dtype_for_mixed_channels() -> None:
    source = optical()
    mixed = source.assign(ndvi=source.B04.astype("float32"))

    with pytest.raises(ValueError, match="dtype"):
        mixed.gs.to_numpy()

    stacked = mixed.gs.to_numpy(dtype="float32")

    assert stacked.dtype == np.dtype("float32")


def test_to_tensor_keeps_the_pixel_dtype_and_the_to_numpy_layout(torch) -> None:
    tensor, context = optical().gs.to_tensor(
        context={
            "transform": read_transform,
            "epsg_code": read_epsg_code,
            "centroid": read_centroid,
        }
    )

    assert list(context) == ["transform", "epsg_code", "centroid"]

    assert tensor.dtype is torch.uint16
    assert tuple(tensor.shape) == (2, 2, 8, 8)
    assert tensor.is_contiguous()
    pixels = optical().gs.to_numpy()
    torch.testing.assert_close(tensor, torch.tensor(pixels))


def build_bands(*colours: str | None) -> xr.Dataset:
    """Bands whose variable names do not hint at their spectral common names."""
    pixels = xr.DataArray(np.ones((2, 2), "uint8"), dims=("y", "x"))
    raster = xr.Dataset({f"b{band}": pixels for band, _ in enumerate(colours)})
    for band, colour in enumerate(colours):
        if colour is not None:
            raster[f"b{band}"].attrs |= attrs.EOBand(common_name=colour).to_attrs()
    return raster


def test_a_plot_without_bands_refuses_a_raster_drawing_no_colour() -> None:
    with pytest.raises(ValueError, match="write_rgb"):
        build_bands(None, "red", "green").gs.plot()


def test_rgb_tracks_the_selected_variables_independently_of_spectral_roles() -> None:
    raster = build_bands("red", "green", "blue", None)
    assert raster.gs.rgb is None

    written = raster.gs.write_rgb("b3", "b0", "b1")

    assert written.gs.rgb == ("b3", "b0", "b1")
    assert written.b2.gs.spectral.common_name == "blue"
    assert written[["b0", "b1"]].gs.rgb is None
    assert written.set_coords("b3").gs.rgb is None


def test_rgb_requires_three_distinct_data_variables() -> None:
    raster = build_bands(None, None).assign_coords(x=[1, 2])

    with pytest.raises(KeyError, match="b2"):
        raster.gs.write_rgb("b0", "b1", "b2")

    with pytest.raises(KeyError, match="x"):
        raster.gs.write_rgb("b0", "b1", "x")

    with pytest.raises(ValueError, match="distinct"):
        raster.gs.write_rgb("b0", "b1", "b0")

    malformed = raster.assign_attrs(rgb='["b0","b1"]')

    with pytest.raises(ValueError, match="rgb"):
        _ = malformed.gs.rgb


@pytest.mark.parametrize(
    ("method", "suffix"), [("to_zarr", ".zarr"), ("to_netcdf", ".nc")]
)
def test_deferred_storage_waits_for_compute(tmp_path, method, suffix):
    source = build_raster().chunk({"y": 1, "x": 1})
    tasks = []
    destination = tmp_path / f"raster{suffix}"
    with Callback(pretask=lambda key, graph, state: tasks.append(key)):
        pending = getattr(source.gs, method)(destination, compute=False)
    assert tasks == []
    assert not destination.exists()
    saved = pending.compute()
    with open_raster(saved) as restored:
        xr.testing.assert_equal(restored, source)


def test_time_bounds_survive_array_conversion() -> None:
    from tests.geodata.conftest import assign_cells, build_raster

    dataset = build_raster(times=2)
    bounds = np.array(
        [["2025-06-01", "2025-06-02"], ["2025-06-11", "2025-06-12"]],
        dtype="datetime64[ns]",
    )
    dataset = assign_cells(dataset, bounds)

    restored = dataset.gs.to_array().gs.to_dataset(dim="band")

    np.testing.assert_array_equal(restored.start_datetime.values, bounds[:, 0])
    np.testing.assert_array_equal(restored.end_datetime.values, bounds[:, 1])
    np.testing.assert_array_equal(restored.red, dataset.red)


def test_decode_matches_native_cf_and_is_idempotent():
    source = build_raster(packed=True).chunk({"x": 1, "y": 1})
    source.red.attrs.update(scale_factor=0.0001, add_offset=-0.1)
    expected = xr.decode_cf(source, decode_coords=False)

    with Callback(pretask=lambda *_: pytest.fail("conversion read pixels")):
        decoded = source.gs.mask_and_scale()

    xr.testing.assert_allclose(decoded, expected)
    assert decoded.red.dtype == expected.red.dtype
    assert isinstance(decoded.red.data, da.Array)
    assert decoded.gs.geobox == source.gs.geobox
    assert "scale_factor" not in decoded.red.attrs
    assert decoded.red.encoding["scale_factor"] == 0.0001
    assert decoded.red.encoding["dtype"] == source.red.dtype
    assert decoded.red.encoding["_FillValue"] == 0
    xr.testing.assert_identical(decoded.gs.mask_and_scale(), decoded)
    assert source.red.attrs["_FillValue"] == 0
    assert "scale_factor" not in source.red.encoding


def test_one_item_reads_its_property_values_and_declared_extensions():
    from geosave.geodata.raster import attrs

    schema = "https://stac-extensions.github.io/eo/v1.1.0/schema.json"
    scene = build_raster(times=2)
    scene = scene.assign_coords(
        cloud=("time", [12.5, np.nan], {"stac_property": "eo:cloud_cover"}),
        platform=((), "sentinel-2b", {"stac_property": "platform"}),
    )
    scene = attrs.stamp_attrs(scene, attrs.StacCollection(extensions=[schema]))

    assert scene.isel(time=0).gs.read_stac_properties() == {
        "eo:cloud_cover": 12.5,
        "platform": "sentinel-2b",
    }
    # A missing value is left out.
    assert scene.isel(time=1).gs.read_stac_properties() == {"platform": "sentinel-2b"}
    with pytest.raises(ValueError):
        scene.gs.read_stac_properties()
    assert scene.gs.stac_extensions == [schema]
    assert build_raster().gs.stac_extensions == []


def test_model_channels_allow_distinct_units_and_require_explicit_dtype():
    source = build_raster()
    source.red.attrs["units"] = "m"
    source.nir.attrs["units"] = "K"
    pixels = source.gs.to_numpy()
    np.testing.assert_array_equal(pixels[0], source.red.values)
    source["nir"] = source.nir.astype("float32")
    with pytest.raises(ValueError, match="dtype"):
        source.gs.to_numpy()
    pixels = source.gs.to_numpy(dtype="float32")
    assert pixels.dtype == np.float32
    source["nir"] = source.nir.expand_dims(layer=[1])
    with pytest.raises(ValueError, match="dimensions"):
        source.gs.to_numpy(dtype="float32")


def test_model_stacking_rejects_empty_or_already_named_channel_axis():
    source = build_raster()
    with pytest.raises(ValueError, match="at least one"):
        source.drop_vars(list(source.data_vars)).gs.to_numpy()
    with pytest.raises(ValueError, match="band dimension"):
        source.expand_dims(band=[0]).gs.to_numpy()


def build_observation():
    grid = geobox(shape=(4, 4))
    product = build_dataset(
        {
            "landcover": (("y", "x"), np.ones((4, 4), dtype="uint8")),
            "probability": (("y", "x"), np.full((4, 4), 0.5, dtype="float32")),
        },
        grid,
        time=np.datetime64("2025-06-01", "ns"),
    )
    product.landcover.attrs.update(
        flag_values=np.array([1, 2], "uint8"), flag_meanings="forest water"
    )
    return product


def test_publish_items_writes_one_file_per_variable(tmp_path):
    from geosave.geodata import stac

    product = build_observation()
    product.attrs["license"] = "CC-BY-4.0"

    (item,) = product.gs.publish_items(tmp_path, id_template="forest-{start:%Y%m%d}")

    assert list(item.assets) == ["landcover", "probability"]
    assert (tmp_path / "forest-20250601/landcover.tif").exists()
    assert item.datetime is not None
    assert stac.create_catalog([item])["id"].tolist() == ["forest-20250601"]
    with open_raster(item.assets["landcover"].href, mask_and_scale=False) as restored:
        assert restored.gs.geobox == product.gs.geobox
        assert restored.attrs["license"] == product.attrs["license"]


def test_publish_items_keeps_bands_and_marked_properties(tmp_path):
    stored = build_raster(times=1).isel(time=0).gs.write_nodata(0)
    source = stored.gs.mask_and_scale()
    source.red.encoding["scale_factor"] = 1.0
    source = source.assign_coords(cloud=((), 12.5, {"stac_property": "eo:cloud_cover"}))

    product = xr.Dataset({"image": source.gs.to_array()})
    (item,) = product.gs.publish_items(tmp_path, id_template="scene")

    assert list(item.assets) == ["image"]
    assert item.properties["eo:cloud_cover"] == 12.5

    asset = item.assets["image"]
    bands = asset.extra_fields["raster:bands"]
    with open_raster(asset.href, mask_and_scale=False) as restored:
        for name, band in zip(("red", "nir"), bands, strict=True):
            assert restored[name].dtype == band["data_type"] == "uint16"
            assert restored[name].gs.nodata == band["nodata"] == 0
            np.testing.assert_array_equal(restored[name].values.squeeze(), stored[name])


def test_publish_assets_on_different_grids(tmp_path):
    from geosave.geodata import stac

    product = build_observation()
    coarse = build_dataset(
        {"scl": (("y", "x"), np.full((2, 2), 4, dtype="uint8"))},
        product.gs.geobox.zoom_out(2),
        time=product.time.values,
    )

    (item,) = stac.raster.publish_items(
        {"landcover": product.landcover, "scl": coarse.scl}, tmp_path
    )

    assert list(item.assets) == ["landcover", "scl"]
    assert item.assets["scl"].extra_fields["proj:shape"] == [2, 2]
    assert item.assets["landcover"].extra_fields["proj:shape"] == [4, 4]
