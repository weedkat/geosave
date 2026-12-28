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


def test_properties_follow_attrs_changed_elsewhere(scene):
    accessor = scene.red.gs
    scene.red.attrs["units"] = "1"

    assert accessor.units == "1"


def test_misspelled_properties_and_impossible_wavelengths_raise(scene):
    with pytest.raises(AttributeError):
        scene.red.gs.centre_wavelength = 0.665
    with pytest.raises(AttributeError):
        scene.gs.licence = "CC0"
    with pytest.raises(ValueError, match="center_wavelength"):
        scene.red.gs.center_wavelength = -0.1

    assert scene.red.attrs == {"units": "m"}
    assert scene.attrs == {"sensor": "MSI"}


def test_band_and_dataset_metadata_stay_on_their_own_level(scene):
    with pytest.raises(AttributeError):
        scene.gs.units = "1"
    with pytest.raises(AttributeError):
        scene.red.gs.title = "Study area"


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
    with pytest.raises(OverflowError):
        scene.red.gs.nodata = 300
    with pytest.raises(ValueError):
        scene.red.gs.nodata = float("nan")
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


@pytest.mark.parametrize(
    ("dtype", "class_id", "error"),
    [
        ("uint8", 300, OverflowError),
        # NumPy would wrap its own integer to 44.
        ("uint8", np.int64(300), ValueError),
        ("float16", 2049, ValueError),
    ],
)
def test_class_ids_must_fit_the_pixel_dtype(dtype, class_id, error):
    band = xr.DataArray(np.zeros((2, 2), dtype), dims=("y", "x"))
    with pytest.raises(error):
        band.gs.class_map = {0: "water", class_id: "palm"}
    assert band.gs.class_map is None


def test_class_names_are_single_words_and_colours_need_a_class(scene):
    with pytest.raises(ValueError, match="single word"):
        scene.red.gs.class_map = {0: "oil palm"}

    scene.red.gs.class_map = {0: "water"}
    with pytest.raises(ValueError, match="unknown class"):
        scene.red.gs.color_map = {1: "#00FF00"}
    with pytest.raises(ValueError, match="RRGGBB"):
        scene.red.gs.color_map = {0: "#00FF"}


def test_quality_bits_are_not_classes(scene):
    scene.red.attrs.update(flag_masks=[2, 8], flag_meanings="cloud shadow")
    assert scene.red.gs.class_map is None
