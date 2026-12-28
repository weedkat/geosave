import dask.config
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from geosave.ml import (
    AlignGrid,
    Composite,
    FillMissing,
    MaskAndScale,
    Normalize,
    Rename,
    SelectBands,
    preprocess_rasters,
)
from tests.geodata.conftest import _refuse
from tests.geodata.raster.scene import build_scene


def test_rename_preserves_raster_identity_and_input_order():
    optical = build_scene().chunk()
    radar = optical.red.rename("VV")
    sources = {"s2": optical, "qa": optical.red > 0, "s1": radar}
    recipe = Rename(mapping={"s1": "radar", "s2": "image"})

    with dask.config.set(scheduler=_refuse):
        prepared = recipe(sources)

    assert list(prepared) == ["image", "qa", "radar"]
    assert prepared["image"] is optical
    assert prepared["radar"] is radar
    assert prepared["radar"].name == "VV"
    assert prepared["qa"] is sources["qa"]
    assert list(sources) == ["s2", "qa", "s1"]


def test_rename_rejects_duplicate_destinations():
    with pytest.raises(ValueError, match="unique"):
        Rename(mapping={"s1": "image", "s2": "image"})


def test_rename_cannot_replace_an_unrelated_raster():
    scene = build_scene()
    with pytest.raises(ValueError, match="image.*already exists"):
        Rename(mapping={"optical": "image"})({"optical": scene, "image": scene.red})


def test_rename_requires_every_source():
    with pytest.raises(KeyError, match="s1"):
        Rename(mapping={"s1": "radar"})({"s2": build_scene()})


def test_rename_swaps_keys_simultaneously():
    scene = build_scene()
    rasters = {"before": scene.red, "after": scene.nir}
    renamed = Rename(mapping={"before": "after", "after": "before"})(rasters)

    assert renamed["after"] is rasters["before"]
    assert renamed["before"] is rasters["after"]


def test_targeted_steps_preserve_an_independently_prepared_input():
    source = build_scene().rename(red="B04", nir="B08")
    radar = build_scene().rename(red="VV", nir="VH")
    raw = {"s1": radar, "s2": source.assign(SCL=source.B04.astype("uint8"))}

    with dask.config.set(scheduler=_refuse):
        data = preprocess_rasters(
            raw,
            [
                SelectBands(bands=["B08", "B04"], targets=["s2"]),
                MaskAndScale(targets=["s2"]),
                AlignGrid(reference="s2", targets=["s1"]),
                Normalize(mean=[0.0, 0.0], std=[1.0, 1.0], targets=["s1"]),
            ],
        )

    assert set(data) == {"s1", "s2"}
    assert list(data["s2"].data_vars) == ["B08", "B04"]
    assert list(data["s1"].data_vars) == ["VV", "VH"]
    assert list(raw["s2"].data_vars) == ["B04", "B08", "SCL"]
    with pytest.raises(TypeError, match="Normalize.*image.*Dataset.*DataArray"):
        Normalize(mean=[0.0], std=[1.0])({"image": source.B04})


def test_a_composite_keeps_only_the_bins_every_source_acquired():
    s2 = build_scene(times=pd.to_datetime(["2025-01-02", "2025-02-02", "2025-03-02"]))
    s1 = build_scene(times=pd.to_datetime(["2025-02-08", "2025-04-09"])).rename(
        red="VV", nir="VH"
    )
    dem = build_scene(times=None).red

    with dask.config.set(scheduler=_refuse):
        monthly = Composite(freq="MS", method="median", targets=["s2", "s1", "dem"])(
            {"s2": s2, "s1": s1, "dem": dem}
        )

    assert monthly["dem"] is dem
    for name in ("s2", "s1"):
        assert monthly[name].time.dt.month.values.tolist() == [2]


def test_interpolation_keeps_the_bins_it_fills():
    s2 = build_scene(times=pd.to_datetime(["2025-01-02", "2025-03-02"]))

    monthly = Composite(
        freq="MS", method="mean", interpolation="linear", targets=["s2"]
    )({"s2": s2})["s2"]

    assert monthly.time.dt.month.values.tolist() == [1, 2, 3]
    assert not monthly.red.sel(time="2025-02").isnull().any()


def test_labelled_array_bands_can_be_selected():
    selected = SelectBands(bands=["nir"], targets=["image"])(
        {"image": build_scene().to_dataarray("band")}
    )
    assert selected["image"].band.values.tolist() == ["nir"]


def test_band_selection_can_keep_the_source_for_another_model_input():
    scene = build_scene().to_dataarray("band")
    data = {"scene": scene}
    recipe = [
        SelectBands(bands=["nir"], targets=["scene"], output="infrared"),
        SelectBands(bands=["red"], targets=["scene"]),
    ]

    with dask.config.set(scheduler=_refuse):
        prepared = preprocess_rasters(data, recipe)

    assert list(data) == ["scene"]
    assert scene.band.values.tolist() == ["red", "nir"]
    xr.testing.assert_identical(prepared["scene"], scene.sel(band=["red"]))
    xr.testing.assert_identical(prepared["infrared"], scene.sel(band=["nir"]))


def test_a_named_raster_step_output_needs_one_target_and_a_free_key():
    with pytest.raises(ValueError, match="one target"):
        SelectBands(bands=["red"], targets=["a", "b"], output="image")

    scene = build_scene()
    with pytest.raises(ValueError, match="image.*already exists"):
        MaskAndScale(targets=["a"], output="image")({"a": scene, "image": scene.red})


def test_composite_keeps_static_rasters_when_a_timeline_is_empty():
    optical = build_scene(times=pd.to_datetime(["2025-01-03", "2025-03-04"]))
    radar = build_scene(
        times=pd.to_datetime(["2025-01-10", "2025-02-12", "2025-03-14"])
    ).rename(red="VV", nir="VH")

    dem = build_scene(times=None).red
    cloud = optical.red > 0
    with dask.config.set(scheduler=_refuse):
        empty = Composite(freq="MS", method="mean", targets=["s2", "s1", "dem"])(
            {
                "s2": optical,
                "s1": radar.isel(time=[]),
                "dem": dem,
                "cloud": cloud,
            }
        )

    assert empty["s2"].sizes["time"] == empty["s1"].sizes["time"] == 0
    assert empty["dem"] is dem
    assert empty["cloud"] is cloud


def test_composite_end_origin_keeps_native_edge_defaults():
    import xarray as xr

    dates = pd.date_range("2025-01-01T06:00", periods=5, freq="19h")
    source = build_scene(times=dates)

    actual = Composite(freq="17h", method="mean", origin="end", targets=["image"])(
        {"image": source}
    )["image"]

    # Bins without an acquisition are left out; the others are the native composite.
    expected = source.gs.composite("17h", "mean", origin="end").dropna(
        "time", how="all"
    )
    xr.testing.assert_identical(actual, expected)


def test_align_grid_reprojects_only_the_target():
    from tests.geodata.raster.scene import GRID

    fine = build_scene(GRID, times=None)
    coarse = build_scene(GRID.zoom_out(2), times=None).red.rename("VV")
    with dask.config.set(scheduler=_refuse):
        aligned = AlignGrid(reference="s2", targets=["s1"])({"s1": coarse, "s2": fine})

    assert aligned["s2"] is fine
    assert aligned["s1"].gs.geobox == fine.gs.geobox
    assert aligned["s1"].notnull().any().compute().item()


def test_single_source_defaults_only_transform_image():
    scene = build_scene()
    auxiliary = scene.red
    recipe = [
        SelectBands(bands=["nir", "red"]),
        MaskAndScale(),
        Normalize(mean=[0, 0], std=[1, 1]),
        FillMissing(value=0),
    ]

    with dask.config.set(scheduler=_refuse):
        prepared = preprocess_rasters({"image": scene, "aux": auxiliary}, recipe)

    assert list(prepared["image"].data_vars) == ["nir", "red"]
    assert prepared["aux"] is auxiliary


def test_model_steps_leave_observation_metadata_out_of_the_channels():
    scene = build_scene(times=pd.to_datetime(["2025-01-01", "2025-01-02"]))
    scene["red"] = scene.red.where(scene.red != 0)
    scene = scene.assign_coords(coverage=("time", [0.9, np.nan]))[["nir", "red"]]
    steps = [
        Normalize(mean=[0.5, 1], std=[1, 2], dtype="float32"),
        FillMissing(value=-1),
    ]

    with dask.config.set(scheduler=_refuse):
        prepared = preprocess_rasters({"image": scene}, steps)

    xr.testing.assert_identical(prepared["image"].coverage, scene.coverage)
    assert prepared["image"].coverage.dtype == scene.coverage.dtype
    np.testing.assert_array_equal(prepared["image"].nir[:, 0, 0], [0, 100])
    np.testing.assert_array_equal(prepared["image"].red[:, 0, 0], [-1, 49.5])


def test_dates_on_metadata_do_not_turn_static_bands_into_a_time_series():
    scene = build_scene(times=None).assign(coverage=("time", [0.8, 0.9]))

    prepared = Composite(freq="MS", method="mean")({"image": scene})

    assert prepared["image"] is scene
