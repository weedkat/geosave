"""Metadata properties read and change the raster's own attrs."""

import numpy as np
import pytest
import xarray as xr


@pytest.fixture
def scene() -> xr.Dataset:
    band = xr.DataArray(np.ones((2, 2), "uint8"), dims=("y", "x"), attrs={"units": "m"})
    return xr.Dataset({"red": band, "nir": band.copy()}, attrs={"sensor": "MSI"})


def test_a_loop_sets_each_band_in_place(scene):
    for name, wavelength in {"red": 0.665, "nir": 0.842}.items():
        scene[name].gs.common_name = name
        scene[name].gs.center_wavelength = wavelength

    assert scene.red.gs.center_wavelength == 0.665
    assert scene.nir.attrs == {
        "units": "m",
        "common_name": "nir",
        "center_wavelength": 0.842,
    }
    assert scene.attrs == {"sensor": "MSI"}


def test_assigning_none_removes_only_that_attribute(scene):
    scene.gs.title = "Study area"
    scene.red.gs.long_name = "Red"
    scene.red.gs.units = None

    assert scene.attrs == {"sensor": "MSI", "title": "Study area"}
    assert scene.gs.license is None
    assert scene.red.attrs == {"long_name": "Red"}


def test_misspelled_and_misplaced_properties_raise(scene):
    for accessor, name in (
        (scene.red.gs, "centre_wavelength"),
        (scene.red.gs, "title"),
        (scene.gs, "units"),
    ):
        with pytest.raises(AttributeError):
            setattr(accessor, name, "value")


def test_nodata_takes_the_pixel_dtype_and_replaces_odcs_name():
    band = xr.DataArray(np.zeros((2, 2), "uint16"), dims=("y", "x"))
    band.attrs["nodata"] = 7
    assert band.gs.nodata == 7

    band.gs.nodata = 65535
    assert band.gs.nodata == 65535
    assert band.attrs == {"_FillValue": 65535}
    assert band.attrs["_FillValue"].dtype == np.uint16

    band.gs.nodata = None
    assert band.gs.nodata is None
    assert band.attrs == {}


def test_nodata_must_fit_the_pixel_dtype(scene):
    # NumPy would wrap its own 65535 to 255.
    for code in (300, np.uint16(65535)):
        with pytest.raises(OverflowError):
            scene.red.gs.nodata = code
    assert scene.red.gs.nodata is None


def test_a_class_legend_is_sorted_replaced_whole_and_removed(scene):
    red = scene.red
    red.gs.class_map = {9: "trees", 2: "water"}
    red.gs.color_map = {9: (0, 128, 0)}

    assert red.gs.class_map == {2: "water", 9: "trees"}
    assert red.gs.color_map == {9: "#008000"}
    assert red.attrs["flag_values"].dtype == red.dtype
    xr.testing.assert_equal(red.cf == "water", red == 2)

    red.gs.class_map = {1: "palm"}
    assert red.gs.class_map == {1: "palm"}
    assert red.gs.color_map is None

    red.gs.class_map = None
    assert red.gs.class_map is None
    assert red.attrs == {"units": "m"}


def test_an_invalid_legend_is_refused(scene):
    # NumPy would wrap its own 300 to 44.
    for class_map in ({0: "oil palm"}, {np.int64(300): "palm"}):
        with pytest.raises(ValueError):
            scene.red.gs.class_map = class_map
    assert scene.red.gs.class_map is None

    scene.red.gs.class_map = {0: "water"}
    for color_map in ({1: "#00FF00"}, {0: "#00FF"}):
        with pytest.raises(ValueError):
            scene.red.gs.color_map = color_map


def test_masks_and_quality_bits_have_no_classes(scene):
    labels = scene.red.gs.write_legend({1: "water", 2: "trees"})
    labels.gs.nodata = 0

    trees = labels == 2
    assert trees.gs.class_map is None
    assert trees.gs.nodata is None
    named = trees.gs.write_legend({0: "other", 1: "trees"})
    assert named.gs.class_map == {0: "other", 1: "trees"}

    scene.red.attrs.update(flag_masks=[2, 8], flag_meanings="cloud shadow")
    assert scene.red.gs.class_map is None
