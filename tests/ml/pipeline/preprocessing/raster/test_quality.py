"""Quality rasters and selected measurements through preprocessing."""

import dask.config
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from geosave.ml import (
    AlignGrid,
    ClassMask,
    Composite,
    MaskAndScale,
    S2CloudlessMask,
    SCLCloudMask,
    SelectBand,
    SelectBands,
    preprocess_rasters,
)
from tests.geodata.conftest import _refuse
from tests.geodata.raster.xarray.features.conftest import sentinel
from tests.geodata.raster.scene import GRID, build_scene


def test_select_band_reads_only_the_named_dataset():
    scene = sentinel({"time": 1})
    rasters = {"image": scene[["B04"]], "qa": scene[["SCL"]]}
    with dask.config.set(scheduler=_refuse):
        with pytest.raises(KeyError, match="SCL"):
            SelectBand(source="image", band="SCL", output="classification")(rasters)
        with pytest.raises(KeyError, match="missing"):
            SelectBand(source="missing", band="SCL", output="classification")(rasters)
        selected = SelectBand(source="qa", band="SCL", output="classification")(rasters)
        assert selected["classification"].data is scene.SCL.data
        assert selected["image"] is rasters["image"]


def test_detector_bands_stay_out_of_the_model_and_use_decoded_l1c():
    scene = sentinel({"time": 1, "y": 16, "x": 16})
    process = [
        S2CloudlessMask(source="s2", output="clouds", probability_threshold=0.5),
        SelectBands(bands=["B04"], targets=["s2"]),
    ]
    with dask.config.set(scheduler=_refuse):
        result = preprocess_rasters({"s2": scene}, process)
    assert list(result["s2"].data_vars) == ["B04"]
    assert result["clouds"].dtype == bool
    assert result["clouds"].dims == scene.B04.dims
    with pytest.raises(KeyError, match="B10"):
        preprocess_rasters({"s2": scene.drop_vars("B10")}, process)
    with pytest.raises(ValueError, match="floating-point L1C"):
        preprocess_rasters({"s2": scene.astype("uint16")}, process)
    packed = scene.copy()
    packed.B04.attrs["scale_factor"] = 0.0001
    with pytest.raises(ValueError, match="packed"):
        preprocess_rasters({"s2": packed}, process)


@pytest.mark.parametrize(("exclude", "january"), [(None, 50), (["clouds"], 0)])
def test_clouds_follow_composite_labels_including_interpolated_gaps(exclude, january):
    times = pd.to_datetime(["2025-01-02", "2025-01-20", "2025-03-05"])
    scene = build_scene(times=times)
    scl = xr.where((scene.red >= 100) & (scene.red < 200), 9, 4)
    optical = scene.assign(SCL=scl)
    process = [
        SelectBand(source="s2", band="SCL", output="classification"),
        SCLCloudMask(source="classification", output="clouds"),
        SelectBands(bands=["red"], targets=["s2"]),
        Composite(
            freq="MS",
            method="median",
            targets=["s2"],
            mask_sources={"clouds": "s2"},
            interpolation="linear",
            exclude=exclude,
        ),
    ]

    with dask.config.set(scheduler=_refuse):
        rasters = preprocess_rasters({"s2": optical}, process)
    clouds = rasters["clouds"]
    assert clouds.dtype == bool
    np.testing.assert_array_equal(clouds.time, rasters["s2"].time)
    np.testing.assert_array_equal(clouds[:, 0, 0], [False, True, False])
    np.testing.assert_allclose(
        rasters["s2"].red[:, 0, 0], [january, january + (200 - january) * 31 / 59, 200]
    )
    np.testing.assert_array_equal(optical.red[:, 0, 0], [0, 100, 200])


def test_clouds_follow_only_the_months_shared_with_radar():
    optical = build_scene(times=pd.to_datetime(["2025-01-01", "2025-02-01"]))
    radar = build_scene(times=pd.to_datetime(["2025-02-08", "2025-04-09"]))
    process = [
        SelectBand(source="s2", band="SCL", output="classification"),
        SCLCloudMask(source="classification", output="clouds"),
        SelectBands(bands=["red"], targets=["s2"]),
        Composite(
            freq="MS",
            method="mean",
            targets=["s2", "s1"],
            mask_sources={"clouds": "s2"},
            exclude=["clouds"],
        ),
    ]
    data = preprocess_rasters(
        {
            "s2": optical.assign(SCL=xr.where(optical.red < 100, 4, 9)),
            "s1": radar,
        },
        process,
    )
    assert data["clouds"].time.dt.month.values.tolist() == [2]
    assert data["clouds"].all().compute().item()
    assert data["s2"].red.isnull().all().compute().item()
    np.testing.assert_array_equal(data["s1"].red[0], radar.red[0])


def test_two_month_composites_share_one_calendar_across_sensors_and_masks():
    radar = build_scene(
        times=pd.to_datetime(["2025-01-15", "2025-03-15", "2025-05-15"])
    )
    optical = build_scene(
        times=pd.to_datetime(["2025-02-10", "2025-03-10", "2025-04-10", "2025-06-10"])
    )
    clouds = (optical.red >= 200) & (optical.red < 300)
    composite = Composite(
        freq="2MS", method="last", targets=["s2", "s1"], mask_sources={"clouds": "s2"}
    )

    with dask.config.set(scheduler=_refuse):
        result = composite(
            {"s2": optical, "s1": radar, "clouds": clouds},
        )

    for raster in result.values():
        assert raster.time.dt.month.values.tolist() == [1, 3, 5]
    for name in ("s1", "s2"):
        ends = result[name].end_datetime
        assert ends.dt.month.values.tolist() == [2, 4, 6]
    np.testing.assert_array_equal(result["s1"].red, radar.red)
    np.testing.assert_array_equal(result["s2"].red, optical.red.isel(time=[0, 2, 3]))
    np.testing.assert_array_equal(result["clouds"][:, 0, 0], [False, True, False])


def test_grid_alignment_uses_nearest_for_clouds_even_with_bilinear_measurements():
    optical = build_scene(GRID.zoom_out(2), times=None)
    scl = xr.where(optical.red < 10, 4, 9)
    process = [
        SelectBand(source="s2", band="SCL", output="classification"),
        SCLCloudMask(source="classification", output="clouds"),
        SelectBands(bands=["red"], targets=["s2"]),
        AlignGrid(
            reference="reference", targets=["s2", "clouds"], resampling="bilinear"
        ),
    ]

    with dask.config.set(scheduler=_refuse):
        result = preprocess_rasters(
            {
                "s2": optical.assign(SCL=scl),
                "reference": build_scene(times=None),
            },
            process,
        )
    clouds = result["clouds"]
    assert clouds.dtype == bool
    assert clouds.gs.geobox == GRID
    np.testing.assert_array_equal(
        clouds, (scl.values == 9).repeat(2, axis=0).repeat(2, axis=1)
    )


def test_aligning_a_flag_to_a_wider_grid_leaves_unobserved_pixels_unflagged():
    reference = build_scene(times=None)
    image = reference.isel(x=slice(0, 5))
    rasters = {"reference": reference, "image": image, "clouds": image.red >= 2}
    align = AlignGrid(reference="reference", targets=["image", "clouds"])

    with dask.config.set(scheduler=_refuse):
        aligned = align(rasters)

    assert aligned["clouds"].dtype == bool
    np.testing.assert_array_equal(aligned["clouds"][:, :5], rasters["clouds"])
    assert not aligned["clouds"][:, 5:].any().compute().item()
    assert aligned["image"].red[:, 5:].isnull().all().compute().item()


def test_unconfigured_inputs_preserve_packing_and_original_dates():
    scene = sentinel()
    scene.B04.attrs["scale_factor"] = 0.1
    data = {"s2": scene}
    result = preprocess_rasters(data, [SelectBands(bands=["B04"], targets=["s2"])])
    xr.testing.assert_identical(result["s2"], scene[["B04"]])


@pytest.mark.parametrize(("method", "overlap"), [("first", 0.0), ("last", 0.4)])
def test_monthly_composites_skip_nodata_and_keep_decoded_zero(method, overlap):
    scene = build_scene(times=pd.to_datetime(["2025-01-02", "2025-01-17"]))
    # At the third pixel the first date's 1000 decodes to valid zero.
    codes = np.array([[2000, 0, 1000, 0], [0, 4000, 5000, 0]], dtype="uint16")
    scene = scene.isel(x=slice(0, 4), y=slice(0, 2))[["red"]]
    scene["red"] = (("time", "y", "x"), np.repeat(codes[:, None, :], 2, axis=1))
    scene.red.attrs.update(_FillValue=0, scale_factor=0.0001, add_offset=-0.1)
    scene = scene.chunk({"time": 1})

    process = [
        MaskAndScale(targets=["image"]),
        Composite(freq="MS", method=method, targets=["image"]),
    ]
    with dask.config.set(scheduler=_refuse):
        result = preprocess_rasters({"image": scene}, process)

    assert list(result) == ["image"]
    assert result["image"].sizes["time"] == 1
    np.testing.assert_allclose(result["image"].red[0, 0], [0.1, 0.3, overlap, np.nan])


def test_masks_are_product_specific_and_another_sensor_cannot_supply_a_band():
    scene = sentinel()
    process = [S2CloudlessMask(source="s2", output="clouds")]
    with pytest.raises(KeyError, match="B10"):
        preprocess_rasters(
            {"s2": scene.drop_vars("B10"), "other": scene[["B10"]]}, process
        )


def test_multiple_masks_share_scl_and_exclude_only_the_requested_pixels():
    scene = build_scene(
        times=pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"])
    )
    scl = xr.where(scene.red < 100, 9, xr.where(scene.red < 200, 11, 1))
    scl.attrs["long_name"] = "Scene classification"
    optical = scene.assign(SCL=scl)
    steps = [
        SelectBand(source="s2", band="SCL", output="classification"),
        SCLCloudMask(source="classification", output="s2_clouds"),
        ClassMask(source="s2", output="snow", band="SCL", values=[11]),
        ClassMask(source="s2", output="saturated", band="SCL", values=[1]),
        SelectBands(bands=["red"], targets=["s2"]),
    ]
    data = {"s2": optical}
    rasters = preprocess_rasters(data, steps)
    assert list(rasters["s2"].data_vars) == ["red"]
    for key in ("s2_clouds", "snow", "saturated"):
        assert "long_name" not in rasters[key].attrs
    np.testing.assert_array_equal(rasters["s2_clouds"][:, 0, 0], [True, False, False])
    np.testing.assert_array_equal(rasters["snow"][:, 0, 0], [False, True, False])
    np.testing.assert_array_equal(rasters["saturated"][:, 0, 0], [False, False, True])

    monthly = Composite(
        freq="MS",
        method="mean",
        targets=["s2"],
        mask_sources={"s2_clouds": "s2", "snow": "s2", "saturated": "s2"},
        exclude=["s2_clouds", "snow"],
    )
    result = preprocess_rasters(data, [*steps, monthly])
    np.testing.assert_array_equal(result["s2"].red[0], scene.red[2])
    assert result["saturated"].all().compute().item()
    assert not result["s2_clouds"].any().compute().item()


def test_supplied_mask_keeps_sum_gaps_and_a_missing_pixel_is_never_a_clear_observation():
    scene = build_scene(
        times=pd.to_datetime(["2025-01-01", "2025-02-01", "2025-03-01"])
    )
    flags = (scene.red >= 100) & (scene.red < 200)
    scene["red"] = scene.red.where(scene.red != 1)
    scene = scene[["red"]].assign(coverage=("time", [0.9, 0.8, 0.7]))
    data = {"image": scene, "haze": flags}
    monthly = Composite(
        freq="MS",
        method="sum",
        targets=["image"],
        mask_sources={"haze": "image"},
        exclude=["haze"],
        interpolation="linear",
    )
    with dask.config.set(scheduler=_refuse):
        result = preprocess_rasters(data, [monthly])
    assert "coverage" not in result["image"]
    np.testing.assert_allclose(result["image"].red[:, 0, 0], [0, 200 * 31 / 59, 200])
    np.testing.assert_array_equal(result["haze"][:, 0, 0], [False, True, False])
    np.testing.assert_array_equal(result["haze"][:, 0, 1], [True, True, False])


def test_supplied_masks_must_match_the_source_before_compositing():
    scene = build_scene()
    process = [
        Composite(
            freq="MS", method="mean", targets=["image"], mask_sources={"haze": "image"}
        )
    ]
    flags = scene.red > 5
    for invalid, message in [
        (flags.astype("uint8"), "boolean"),
        (flags.expand_dims(band=[0]), "dimensions"),
        (flags.isel(time=[0]), "dates"),
        (flags.assign_coords(x=flags.x + 5), "grid"),
    ]:
        with pytest.raises(ValueError, match=message):
            preprocess_rasters({"image": scene, "haze": invalid}, process)

    monthly = Composite(freq="MS", method="mean", targets=["image"], exclude=["mist"])
    with pytest.raises(ValueError, match="mist"):
        preprocess_rasters({"image": scene, "haze": flags}, [monthly])


@pytest.mark.parametrize(
    ("method", "exclude", "red", "clouds"),
    [
        ("first", None, [0, 101, 2, np.nan], [True, False, True, True]),
        ("last", None, [100, 101, 2, np.nan], [False, False, True, True]),
        ("first", ["clouds"], [100, 101, np.nan, np.nan], [False, False, True, True]),
    ],
)
def test_composite_selects_the_same_date_for_all_bands_and_masks(
    method, exclude, red, clouds
):
    scene = build_scene(times=pd.to_datetime(["2025-01-02", "2025-01-17"]))
    # Early is cloudy, late is clear. Column 4 only has complementary gaps.
    early = scene.red < 100
    scene = scene.assign(
        SCL=xr.where(early, 9, 4),
        red=scene.red.where(~scene.red.isin([102, 103])),
        nir=scene.nir.where(~scene.red.isin([1, 3])),
    ).chunk({"time": 1})
    process = [
        SelectBand(source="image", band="SCL", output="classification"),
        SCLCloudMask(source="classification", output="clouds"),
        SelectBands(bands=["red", "nir"], targets=["image"]),
        Composite(
            freq="MS",
            method=method,
            targets=["image"],
            mask_sources={"clouds": "image"},
            exclude=exclude,
        ),
    ]
    newest_first = scene.isel(time=[1, 0])
    with dask.config.set(scheduler=_refuse):
        result = preprocess_rasters({"image": newest_first}, process)

    image = result["image"].compute()
    mask = result["clouds"].compute()
    np.testing.assert_allclose(image.red[0, 0, :4], red)
    np.testing.assert_allclose(image.nir[0, 0, :4], np.array(red) + 0.5)
    np.testing.assert_array_equal(mask[0, 0, :4], clouds)
    assert mask.dtype == bool
    np.testing.assert_array_equal(mask.time, image.time)


def test_first_skips_unknown_quality_and_keeps_the_flag_of_the_selected_date():
    scene = build_scene(times=pd.to_datetime(["2025-01-02", "2025-01-17"]))
    scl = xr.where(scene.red < 100, 0, 9).astype("uint8")
    scl.gs.nodata = 0
    process = [
        SelectBand(source="qa", band="SCL", output="classification"),
        SCLCloudMask(source="classification", output="clouds"),
        ClassMask(source="qa", output="unknown", band="SCL", values=[0]),
        SelectBands(bands=["red"], targets=["image"]),
        MaskAndScale(targets=["image"]),
        Composite(
            freq="MS",
            method="first",
            targets=["image"],
            mask_sources={"clouds": "image", "unknown": "image"},
            exclude=["unknown"],
        ),
    ]
    data = {"image": scene, "qa": scene.assign(SCL=scl)[["SCL"]]}
    with dask.config.set(scheduler=_refuse):
        result = preprocess_rasters(data, process)

    np.testing.assert_array_equal(result["image"].red[0], scene.red[1])
    assert result["clouds"].all().compute().item()
