from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from affine import Affine
from dask.callbacks import Callback
from odc.geo.geobox import GeoBox

from geosave.geodata.raster import attrs
from geosave.geodata.io.openers import open_raster
from geosave.geodata.raster.context.readers import CONTEXT_READERS
from geosave.geodata.raster.context.spatial import read_transform
from geosave.geodata.raster.context.typing import EPSGCode
from tests.conftest import build_dataarray, build_dataset
from tests.geodata.conftest import build_raster, geobox
from tests.geodata.raster.conftest import optical


def test_a_band_reads_with_the_grid_trailing() -> None:
    box = geobox()
    scrambled = build_dataset(
        {"pixels": (("y", "x", "band"), np.zeros((8, 8, 3), "uint16"))}, box
    )["pixels"].assign_coords(band=["r", "g", "b"])

    pixels = scrambled.gs.to_numpy()

    assert pixels.shape == (3, 8, 8)


def test_a_band_carrying_no_band_axis_reads_without_one() -> None:
    band = optical()["B04"]

    pixels = band.gs.to_numpy()
    stacked = optical()[["B04"]].gs.to_numpy()

    assert pixels.shape == (2, 8, 8)
    assert stacked.shape == (2, 1, 8, 8)


def test_a_band_converts_without_gaining_a_band_axis(torch) -> None:
    tensor, context = optical().B04.gs.to_tensor(
        context={"transform": read_transform, "crs": CONTEXT_READERS[EPSGCode]}
    )

    assert list(context) == ["transform", "crs"]
    assert context["crs"].item() == 32633

    assert tensor.dtype is torch.uint16
    assert tuple(tensor.shape) == (2, 8, 8)


def test_split_requires_one_band_per_variable_name() -> None:
    image = build_raster().gs.to_array().isel(band=[0, 0, 1])
    image = image.assign_coords(long_name=("band", ["Red", "Red copy", "NIR"]))

    with pytest.raises(ValueError, match="unique"):
        image.gs.to_dataset()


def test_reopened_stack_splits_into_independently_stored_bands(tmp_path) -> None:
    scene = build_raster(packed=True)
    scene.red.attrs["long_name"] = "Red"
    scene.nir.attrs["long_name"] = "Near infrared"

    stack = scene.gs.to_array().rename("image")
    source = stack.gs.to_netcdf(tmp_path / "stack.nc")

    with open_raster(source, chunks={}, create_default_indexes=False) as stored:
        path = stored.image.gs.to_netcdf(tmp_path / "bands.nc", dim="band")

    with open_raster(path) as restored:
        assert restored.gs.geobox == scene.gs.geobox
        for name, band in scene.data_vars.items():
            assert restored[name].attrs["long_name"] == band.attrs["long_name"]
            assert (
                "long_name"
                not in restored[name].encoding.get("coordinates", "").split()
            )
            assert restored[name].gs.packing == band.gs.packing
            np.testing.assert_array_equal(restored[name], band)


def test_to_dataset_recovers_only_the_attrs_every_band_shared() -> None:
    scene = (
        build_raster()
        .gs.write_packing(attrs.CFPacking(scale_factor=1e-4))
        .gs.write_nodata(0, target=["red"])
        .gs.write_nodata(65535, target=["nir"])
    )

    decoded = scene.gs.mask_and_scale()
    restored = decoded.gs.to_array().gs.to_dataset(dim="band")

    xr.testing.assert_allclose(restored.red, decoded.red)
    xr.testing.assert_allclose(restored.nir, decoded.nir)
    assert restored.red.gs.packing is None
    assert restored.nir.gs.packing is None
    shared = scene.gs.write_nodata(0).gs.to_array().gs.to_dataset(dim="band")
    assert shared.red.gs.nodata == shared.nir.gs.nodata == 0


def _band(dtype: str) -> xr.DataArray:
    return xr.DataArray(np.zeros(2, dtype), dims="x")


def test_class_codes_must_fit_the_active_and_stored_dtypes_exactly() -> None:
    raw = _band("uint8").gs.write_nodata(255)
    decoded = raw.gs.mask_and_scale()

    for band in (raw, decoded):
        with pytest.raises(ValueError, match="uint8"):
            band.gs.write_flags({0: "bg", 300: "palm"})

    with pytest.raises(ValueError, match="float16"):
        _band("float16").gs.write_flags({0: "bg", 2049: "palm"})

    large = 2**63 + 1
    labelled = _band("uint64").gs.write_flags({large: "palm"})

    assert labelled.gs.flags.class_map == {large: "palm"}


def test_a_legend_marks_integer_measurements_as_classes() -> None:
    band = _band("uint8").assign_attrs(units="1")

    coded = band.gs.write_flags({0: "bg", 1: "palm"})

    assert not band.gs.is_categorical
    assert coded.gs.is_categorical


@pytest.mark.parametrize(
    ("method", "suffix"), [("to_zarr", ".zarr"), ("to_netcdf", ".nc")]
)
def test_band_store_returns_native_path_after_deferred_write(tmp_path, method, suffix):
    from dask.delayed import Delayed
    from upath import UPath

    band = build_raster(times=2).red
    destination = tmp_path / f"red{suffix}"
    pending = getattr(band.gs, method)(destination, compute=False)
    assert isinstance(pending, Delayed)
    assert not destination.exists()
    saved = pending.compute()
    assert isinstance(saved, UPath)
    assert saved == destination
    with open_raster(saved) as restored:
        np.testing.assert_array_equal(restored.red, band)
        assert restored.gs.geobox == band.gs.geobox


GRID = GeoBox((2, 3), Affine(1, 0, 10, 0, -1, 20), "EPSG:4326")


def landcover(class_map=None, color_map=None) -> xr.DataArray:
    """Build a class band, one pixel of it naming no class."""
    codes = np.array([[1, 1, 1], [1, 1, 9]], dtype="uint8")
    band = build_dataarray(codes, GRID, dims=("y", "x"))
    return band if class_map is None else band.gs.write_flags(class_map, color_map)


def test_colorize_refuses_a_band_without_classes() -> None:
    with pytest.raises(ValueError, match="lists no classes"):
        landcover(None).gs.colorize()


def test_colorize_draws_the_classes_lazily_on_the_dated_grid() -> None:
    band = landcover({1: "water"}, {1: "#0000ff"})
    band = band.assign_coords(time=np.datetime64("2025-01-01")).chunk({"x": 1})

    with Callback(pretask=lambda *_: pytest.fail("colorize computed pixels")):
        colored = band.gs.colorize()

    assert colored.chunks is not None
    assert colored.dims == ("band", "y", "x")
    assert list(colored.band.values) == ["red", "green", "blue"]
    assert colored.gs.geobox == GRID
    assert not colored.gs.is_categorical
    xr.testing.assert_identical(colored.time, band.time)
    assert colored.dtype == np.float32

    pixels = colored.compute()
    np.testing.assert_array_equal(pixels.sel(band="blue")[0], np.ones(3))
    assert np.isnan(pixels.values[:, 1, 2]).all()


def test_class_codes_keep_their_values_and_legend_after_masking():
    raw = xr.DataArray(np.array([1, 255], "uint8"), dims="x")
    raw = raw.gs.write_flags({1: "trees"}).gs.write_nodata(255)
    assert np.isnan(raw.gs.mask_and_scale()[1])
    assert raw.gs.mask_and_scale().values[0] == 1
    assert raw.gs.mask_and_scale().gs.flags == raw.gs.flags


def test_stacking_and_splitting_keep_dataset_attrs_apart_from_pixel_meaning() -> None:
    scene = build_raster(times=1, packed=True).assign_attrs(
        title="scene", **attrs.StacCollection(collection={"id": "s2"}).to_attrs()
    )
    scene["red"].attrs["long_name"] = "Red"

    image = scene.gs.to_array()
    restored = image.gs.to_dataset()

    assert list(restored.data_vars) == image.band.values.tolist()
    assert restored.gs.geobox == scene.gs.geobox
    assert restored.attrs == scene.attrs
    assert restored.red.gs.packing == scene.red.gs.packing
    # A variable's own attrs ride along `band` as coords and come back to it.
    assert restored.red.attrs["long_name"] == "Red"
    assert "long_name" not in restored.nir.attrs
    assert "title" not in restored.red.attrs
