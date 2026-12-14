"""CF variable attribute groups: description, packing and flags."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from geosave.geodata.raster import attrs
from tests.conftest import write_cogs
from tests.geodata.raster.attrs.conftest import _band
from tests.geodata.conftest import flat


def _described(**band_attrs: object) -> xr.DataArray:
    return xr.DataArray(np.zeros((2, 2), "uint16"), dims=("y", "x"), attrs=band_attrs)


def test_description_reads_cf_chapter_3_attrs() -> None:
    red = _described(
        long_name="Red reflectance",
        standard_name="surface_bidirectional_reflectance",
        units="1",
        cell_methods="time: mean",
    )

    found = red.gs.description

    assert found == attrs.CFDescription(
        long_name="Red reflectance",
        standard_name="surface_bidirectional_reflectance",
        units="1",
    )


def test_cf_and_odc_fill_values_must_agree_across_text_and_numeric_attrs() -> None:
    parsed = attrs.CFPacking.from_attrs({"_FillValue": np.uint16(0), "nodata": "0"})

    assert parsed is not None and type(parsed.fill_value) is int
    assert parsed.to_attrs() == {"_FillValue": 0}

    with pytest.raises(ValueError, match="_FillValue as 0 but nodata as 1"):
        attrs.CFPacking.from_attrs({"_FillValue": "0", "nodata": 1})


def test_packing_types_stored_codes_separately_from_the_scale() -> None:
    packing = attrs.CFPacking.from_attrs(
        {
            "scale_factor": np.float32(0.1),
            "_FillValue": 255.0,
            "missing_value": [0, 1],
            "valid_range": [2, 254],
        }
    )
    assert packing is not None

    typed = packing.for_dtype(np.dtype("uint8"))
    stored = typed.to_attrs()

    assert typed.nodata == 255
    assert typed.valid_bounds == (2, 254)
    assert type(stored["_FillValue"]) is np.uint8
    assert type(stored["scale_factor"]) is np.float32
    for key in ("missing_value", "valid_range"):
        assert stored[key].dtype == np.uint8

    changed = typed.model_copy(
        update={"fill_value": np.float32(0.1), "missing_value": None}
    )
    floating = changed.for_dtype(np.dtype("float32"))

    assert floating.nodata == np.float32(0.1).item()
    assert type(floating.to_attrs()["_FillValue"]) is np.float32
    assert "missing_value" not in floating.to_attrs()
    assert typed.nodata == 255


def test_missing_codes_require_exact_storage_and_a_unique_default() -> None:
    single = attrs.CFPacking(missing_value=0)
    multiple = attrs.CFPacking(missing_value=[0, 255])

    assert single.nodata == 0
    assert multiple.nodata is None

    codes = np.array([2**64 - 2, 2**64 - 1], dtype="uint64")
    large = attrs.CFPacking.from_attrs({"missing_value": codes})
    assert large is not None
    assert large.for_dtype(codes.dtype).missing_value == codes.tolist()

    floating = attrs.CFPacking(fill_value=np.nan).for_dtype(np.dtype("float32"))
    assert np.isnan(floating.to_attrs()["_FillValue"])

    for value in (2.99, float("nan")):
        with pytest.raises(ValueError):
            attrs.CFPacking(fill_value=value).for_dtype(np.dtype("uint16"))

    with pytest.raises(OverflowError):
        attrs.CFPacking(missing_value=[0, 256]).for_dtype(np.dtype("uint8"))


def test_valid_bounds_require_one_ordered_range() -> None:
    assert attrs.CFPacking(valid_min=2).valid_bounds == (2, None)
    assert attrs.CFPacking(valid_max=5).valid_bounds == (None, 5)

    for invalid in (
        {"valid_range": [1]},
        {"valid_range": [2, 1]},
        {"valid_range": [1, 2], "valid_min": 1},
        {"valid_min": 2, "valid_max": 1},
        {"valid_min": np.nan},
    ):
        with pytest.raises(ValueError, match="valid_"):
            attrs.CFPacking.model_validate(invalid)


@pytest.mark.parametrize(
    "legend",
    [
        {"classes": {0: "water"}},
        {"class_map": {0: "water"}, "colors": {0: "#0000ff"}},
    ],
)
def test_obsolete_constructor_keys_cannot_silently_drop_a_legend(legend) -> None:
    with pytest.raises(ValueError, match="class_map.*color_map"):
        attrs.CFFlags.model_validate(legend)


def test_gdal_text_flags_ignore_unrelated_mapping_attributes() -> None:
    band = _band(
        flag_values="[0, 1]",
        flag_meanings="bg palm",
        class_map={5: "other"},
        classes={5: "other"},
        colors={5: "#0000ff"},
    )

    flags = band.gs.flags

    assert flags is not None
    assert flags.class_map == {0: "bg", 1: "palm"}


def test_netcdf_preserves_a_single_class_and_a_single_bit_mask(tmp_path) -> None:
    from geosave.geodata.io.openers import open_raster

    band = _label_raster().label
    masks = np.array([1], dtype=band.dtype)
    raster = xr.Dataset(
        {
            "label": band.gs.write_nodata(255)
            .gs.mask_and_scale()
            .gs.write_flags({1: "palm"}),
            "quality": band.assign_attrs(flag_masks=[1], flag_meanings="cloud"),
            "floating": band.astype("float32").gs.write_flags({1: "palm"}),
        }
    )

    path = raster.gs.to_netcdf(tmp_path / "flags.nc")

    with open_raster(path, mask_and_scale=False) as restored:
        label_flags = restored.label.gs.flags
        bits = restored.quality.gs.flags

        assert label_flags is not None and label_flags.class_map == {1: "palm"}
        assert bits is not None and bits.class_map is None
        assert bits.flag_masks == [1]

        assert label_flags == raster.label.gs.flags
        assert restored.floating.gs.flags == label_flags
        assert (
            restored.label.attrs["flag_values"].dtype
            == restored.label.dtype
            == band.dtype
        )
        assert restored.floating.attrs["flag_values"].dtype == np.float32
        np.testing.assert_array_equal(bits.to_attrs()["flag_masks"], masks, strict=True)


def test_output_encoding_cannot_change_class_ids(tmp_path) -> None:
    labels = _label_raster().astype("uint16").gs.write_flags({0: "bg", 300: "palm"})

    with pytest.raises(ValueError, match="uint8"):
        labels.gs.to_netcdf(
            tmp_path / "labels.nc", encoding={"label": {"dtype": "uint8"}}
        )


@pytest.mark.parametrize(
    ("given", "match"),
    [
        ({"flag_values": [0, 1], "flag_meanings": "bg"}, "2 pixel values"),
        ({"class_map": {0: "two words"}}, "contain spaces"),
    ],
)
def test_a_listing_that_does_not_line_up_is_refused(given, match) -> None:
    with pytest.raises(ValueError, match=match):
        attrs.CFFlags.model_validate(given)


def _label_raster() -> xr.Dataset:
    from odc.geo.geobox import GeoBox

    from tests.conftest import build_dataset

    grid = GeoBox.from_bbox((0, 0, 40, 40), "EPSG:32633", resolution=10)
    class_ids = np.array([[0, 1, 0, 1]] * 4, "uint8")

    return build_dataset({"label": (("y", "x"), class_ids)}, grid)


@pytest.mark.parametrize("suffix", ["zarr", "nc", "tif"])
def test_flags_and_colours_survive_each_raster_format(tmp_path, suffix) -> None:
    from geosave.geodata.io.openers import open_raster

    labelled = _label_raster().gs.write_flags(
        {0: "bg", 1: "palm"}, {0: "#000000", 1: "#00ff00"}
    )
    path = tmp_path / f"label.{suffix}"

    if suffix == "zarr":
        written = labelled.gs.to_zarr(path)
    elif suffix == "nc":
        written = labelled.gs.to_netcdf(path)
    else:
        (file,) = flat(write_cogs(labelled, path.parent, format_paths=path.name))
        written = str(file)

    with open_raster(written) as restored:
        assert restored.label.gs.flags == labelled.label.gs.flags


def test_colour_hints_read_alike_however_they_are_spelled() -> None:
    class_map = {0: "water", 1: "trees"}
    band = _band()

    hexed = band.gs.write_flags(class_map, {0: "#000000", 1: "#00ff00"})
    channels = band.gs.write_flags(class_map, {0: (0, 0, 0), 1: (0, 255, 0)})
    gdal_text = attrs.CFFlags.from_attrs(
        {
            "flag_values": [0, 1],
            "flag_meanings": "water trees",
            "color_hints": '[[0, 0, 0], "00ff00"]',
        }
    )

    assert gdal_text is not None
    assert hexed.gs.flags == channels.gs.flags == gdal_text
    assert gdal_text.color_hints == ["000000", "00FF00"]


def test_class_and_color_maps_use_the_same_ids_in_storage_and_in_memory() -> None:
    class_map = {9: "trees", 2: "water"}
    color_map = {2: "#0000FF", 9: "#00FF00"}

    flags = attrs.CFFlags.model_validate(
        {"class_map": class_map, "color_map": color_map}
    )
    labelled = _band().gs.write_flags(class_map=class_map, color_map=color_map)

    assert flags.class_map == class_map
    assert flags.color_map == labelled.gs.color_map == color_map
    assert flags.to_attrs() == {
        "flag_values": [2, 9],
        "flag_meanings": "water trees",
        "color_hints": '["0000FF","00FF00"]',
    }
    assert labelled.gs.flags == flags


def test_classes_without_a_colour_take_their_palette_colour() -> None:
    from geosave.geodata.raster.utils.palette import CATEGORY_PALETTE

    labelled = _band().gs.write_flags(
        class_map={0: "water", 1: "trees", 2: "crops"}, color_map={1: "#00ff00"}
    )

    assert labelled.gs.color_map == {
        0: CATEGORY_PALETTE[0].upper(),
        1: "#00FF00",
        2: CATEGORY_PALETTE[2].upper(),
    }


def test_one_colour_hint_per_class_is_required() -> None:
    with pytest.raises(ValueError, match="colour hints"):
        attrs.CFFlags(
            flag_values=[0, 1], flag_meanings="water trees", color_hints=["000000"]
        )
