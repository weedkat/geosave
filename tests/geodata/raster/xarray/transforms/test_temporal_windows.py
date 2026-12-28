"""Split named rasters into windows by acquisition date and join the results."""

import dask.config
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import geosave as gs
from tests.geodata.conftest import _refuse
from tests.geodata.raster.scene import build_scene


def test_named_sensors_share_a_calendar_and_keep_their_acquisition_dates():
    optical = build_scene(
        times=pd.to_datetime(["2025-03-02", "2025-01-15", "2025-01-29"])
    )
    radar = build_scene(times=pd.to_datetime(["2025-02-07", "2025-04-10"])).red
    dem = build_scene(times=None).nir

    with dask.config.set(scheduler=_refuse):
        (pair,) = gs.iter_temporal_windows(
            {"optical": optical, "radar": radar, "dem": dem}, "2MS", size=2
        )

    xr.testing.assert_identical(pair["optical"], optical.isel(time=[2, 0]))
    xr.testing.assert_identical(pair["radar"], radar)
    assert pair["dem"] is dem


def test_a_missing_month_interrupts_windows_and_can_fail_before_the_first_group():
    scene = build_scene()
    with dask.config.set(scheduler=_refuse):
        pairs = list(
            gs.iter_temporal_windows({"s2": scene}, "MS", size=2, keep="first")
        )
        june, july, september, october = gs.iter_temporal_windows(
            {"s2": scene.red}, "MS"
        )
        with pytest.raises(ValueError, match=r"incomplete MS buckets .*2025-08-01"):
            next(gs.iter_temporal_windows({"s2": scene}, "MS", size=2, missing="raise"))

    xr.testing.assert_identical(pairs[0]["s2"], scene.isel(time=[0, 3]))
    xr.testing.assert_identical(pairs[1]["s2"], scene.isel(time=[5, 6]))
    for band, position in zip(
        [june, july, september, october], [2, 4, 5, 7], strict=True
    ):
        xr.testing.assert_identical(band["s2"], scene.red.isel(time=position))


def test_static_and_scalar_dated_inputs_pass_through_once():
    label = build_scene().red.isel(time=0)
    dem = build_scene(times=None)
    (group,) = gs.iter_temporal_windows({"dem": dem, "label": label}, size=2)
    assert group["label"] is label
    assert group["dem"] is dem


def test_concat_uses_the_full_period_of_each_window_without_reading_pixels():
    scene = build_scene()
    with dask.config.set(scheduler=_refuse):
        groups = gs.iter_temporal_windows({"s2": scene}, "MS", size=2)
        pairs = [group["s2"] for group in groups]
        means = [pair.mean("time") for pair in pairs]
        spans = [pair.gs.timespan for pair in pairs]
        result = gs.concat_temporal_windows(means, spans)

    assert result.gs.geobox == scene.gs.geobox
    assert result.red.dims == ("time", "y", "x")
    np.testing.assert_array_equal(result.time, scene.time[[2, 5]])
    np.testing.assert_array_equal(result.start_datetime, result.time)
    np.testing.assert_array_equal(result.end_datetime, scene.time[[4, 7]])
    np.testing.assert_allclose(result.red[1], means[1].red)


def test_concat_refuses_mismatched_grids_and_missing_dates():
    scene = build_scene().red
    one, two = scene.isel(time=0), scene.isel(time=1)
    spans = [one.gs.timespan, two.gs.timespan]

    with dask.config.set(scheduler=_refuse):
        assert gs.concat_temporal_windows([one], [None]) is one
        with pytest.raises(ValueError, match="timeless"):
            gs.concat_temporal_windows([one, two], [None])
        with pytest.raises(xr.AlignmentError, match="grid"):
            gs.concat_temporal_windows([one, two.assign_coords(x=two.x + 10)], spans)
