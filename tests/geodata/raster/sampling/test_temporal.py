"""Time labels group into temporal groups of consecutive buckets without reading pixels."""

from collections.abc import Iterable, Iterator, Sequence
from typing import assert_type

import dask.config
import pandas as pd
import pytest
import xarray as xr
from dask.callbacks import Callback

from geosave.errors import RasterValidationError
from geosave.geodata.raster.sampling.chipper import RasterChipper
from geosave.geodata.raster.sampling.temporal import iter_temporal, stack_temporal
from tests.geodata.conftest import _refuse, build_raster
from tests.geodata.raster.sampling.conftest import (
    DATES,
    build_scene,
    build_tree,
    format_times,
)


def test_sequences_and_single_raster_or_stream_preserve_the_element_type():
    scene = build_scene()
    sequence: Sequence[xr.Dataset] = (scene,)
    assert_type(iter_temporal(sequence, "D"), Iterator[xr.Dataset])

    # A DataArray also implements Iterable[Any]. The direct branch must keep its type.
    def first(source: xr.DataArray | Iterable[xr.Dataset]):
        groups = assert_type(
            iter_temporal(source, "D"), Iterator[xr.DataArray | xr.Dataset]
        )
        chipper = RasterChipper(groups, size=4)
        return assert_type(chipper[0], xr.DataArray | xr.Dataset)

    band_chip = first(scene.red)
    dataset_chip = first(iter(sequence))
    xr.testing.assert_identical(band_chip, dataset_chip.red)


@pytest.mark.parametrize(
    ("keep", "expected"),
    [
        ("first", [["06-03", "07-08"], ["09-11", "10-01"]]),
        ("last", [["06-28", "07-23"], ["09-11", "10-21"]]),
    ],
)
def test_a_bucket_keeps_one_observation_and_an_empty_bucket_ends_a_group(
    keep, expected
):
    groups = iter_temporal([build_tree()], "MS", size=2, keep=keep)

    assert [format_times(w["image"]) for w in groups] == expected


def test_monthly_groups_are_dated_images_or_strided_sequences():
    tree = build_tree()

    singles = list(iter_temporal(tree, "MS"))
    pairs = list(iter_temporal(tree, "MS", size=2, stride=2))

    image = singles[0]["image"].to_dataset()
    assert image.red.dims == ("y", "x")
    assert image.time.ndim == 0
    assert [format_times(group["image"]) for group in singles] == [
        "06-28",
        "07-23",
        "09-11",
        "10-21",
    ]

    assert [format_times(group["image"]) for group in pairs] == [["06-28", "07-23"]]


def test_a_dataset_and_a_dataarray_split_into_lazy_groups():
    scene = build_scene()
    scene = scene.assign_coords(
        start_datetime=("time", DATES), end_datetime=("time", DATES)
    )
    tasks = []
    with Callback(pretask=lambda *args: tasks.append(args[0])):
        groups = list(iter_temporal([scene], "MS", size=2, keep="last"))
        band_groups = list(iter_temporal([scene["red"]], "MS", size=2, keep="first"))

    assert tasks == []
    assert [format_times(group) for group in groups] == [
        ["06-28", "07-23"],
        ["09-11", "10-21"],
    ]
    assert groups[0]["red"].chunks is not None
    # The period coordinates follow their time labels.
    assert (
        groups[1]["start_datetime"].values.tolist()
        == scene["start_datetime"].values[[5, 7]].tolist()
    )
    assert (groups[0]["red"].values == scene["red"].values[[2, 4]]).all()
    assert [format_times(group) for group in band_groups] == [
        ["06-03", "07-08"],
        ["09-11", "10-01"],
    ]


def test_a_tree_groups_its_dated_nodes_and_keeps_static_ones_whole():
    tree = build_tree()

    groups = list(iter_temporal([tree], "MS", size=2))

    assert len(groups) == 2
    assert format_times(groups[1]["image"]) == ["09-11", "10-21"]
    assert dict(groups[1]["label"].sizes) == {"y": 10, "x": 10}


def test_a_raster_without_a_time_dimension_is_its_own_one_group():
    undated = [
        build_scene(times=None),
        build_scene().isel(time=0),
        build_tree(times=None),
        build_scene().rename_dims(time="observation"),
    ]

    for raster in undated:
        (group,) = iter_temporal(raster, "MS")
        xr.testing.assert_identical(group, raster)


def test_a_scalar_dated_leaf_accompanies_groups_and_alone_is_one_group():
    scene = build_scene()
    static = scene.isel(time=0)
    tree = xr.DataTree.from_dict({"image": scene, "label": static})
    group = next(iter_temporal([tree], "MS", size=2))
    xr.testing.assert_identical(group["label"].to_dataset(), static)

    assert list(iter_temporal([xr.DataTree(static)], "MS", size=2))[0].identical(
        xr.DataTree(static)
    )
    with pytest.raises(TypeError, match="not datetimes"):
        next(iter_temporal([scene.assign_coords(time=range(len(DATES)))], "MS"))


def test_each_input_keeps_its_own_timeline_and_is_requested_on_demand():
    consumed = []

    def rasters():
        for month in (1, 2):
            consumed.append(month)
            start = pd.Timestamp(2025, month, 1)
            yield build_scene(times=pd.date_range(start, periods=2))

    groups = iter_temporal(rasters(), "D", size=2)
    assert consumed == []
    assert format_times(next(groups)) == ["01-01", "01-02"]
    assert consumed == [1]
    assert [format_times(group) for group in groups] == [["02-01", "02-02"]]


def test_sampling_keeps_source_positions_on_a_shared_unsorted_timeline():
    source = build_raster(times=2).isel(time=[1, 0, 0]).chunk()
    tree = xr.DataTree.from_dict({"image": source, "label": build_raster()})

    with dask.config.set(scheduler=_refuse):
        groups = list(iter_temporal([tree], "D", keep="last"))

    assert len(groups) == 2
    for group, position in zip(groups, [2, 0], strict=True):
        xr.testing.assert_identical(
            group["image"].gs.to_dataset(), source.isel(time=position)
        )
        xr.testing.assert_identical(
            group["label"].gs.to_dataset(), tree["label"].gs.to_dataset()
        )


def test_independent_timelines_meet_by_bucket_without_reading_pixels():
    source = build_raster(times=2).chunk()
    tree = xr.DataTree.from_dict({"a": source, "b": source.isel(time=[1, 0])})

    with dask.config.set(scheduler=_refuse):
        groups = list(iter_temporal([tree], "D"))

    for group, day in zip(groups, [0, 1], strict=True):
        expected = source.isel(time=day)

        xr.testing.assert_identical(group["a"].to_dataset(), expected)
        xr.testing.assert_identical(group["b"].to_dataset(), expected)


def build_sensors() -> xr.DataTree:
    """Sentinel-2 and Sentinel-1 on their own dates, and a static label."""
    s2 = build_scene(times=pd.DatetimeIndex(["2025-06-03", "2025-06-28", "2025-07-23"]))
    s1 = build_scene(times=pd.DatetimeIndex(["2025-06-10", "2025-07-04", "2025-07-16"]))
    return xr.DataTree.from_dict(
        {
            "s2": s2,
            "s1": s1[["red"]].rename(red="vv"),
            "label": build_tree()["label"].to_dataset(),
        }
    )


def test_sensors_on_their_own_dates_share_monthly_buckets():
    groups = list(iter_temporal(build_sensors(), "MS", size=2))

    assert len(groups) == 1
    assert format_times(groups[0]["s2"]) == ["06-28", "07-23"]
    assert format_times(groups[0]["s1"]) == ["06-10", "07-16"]
    assert dict(groups[0]["label"].to_dataset().sizes) == {"y": 10, "x": 10}


def test_a_bucket_empty_in_one_sensor_skips_or_refuses_the_group():
    tree = build_sensors()
    tree["s1"] = tree["s1"].to_dataset().isel(time=[1, 2])  # July only

    assert [format_times(group["s2"]) for group in iter_temporal(tree, "MS")] == [
        "07-23"
    ]

    with pytest.raises(ValueError, match=r"incomplete MS buckets \['2025-06-01'\]"):
        next(iter_temporal(tree, "MS", missing="raise"))


def test_a_group_holding_time_selects_its_nodes_together():
    scene = build_scene()
    tree = xr.DataTree.from_dict(
        {
            "/": xr.Dataset(attrs={"title": "monthly"}),
            "s2": xr.Dataset(coords={"time": scene.time}),
            "s2/image": scene.drop_vars("time"),
            "label": build_tree()["label"].to_dataset(),
        }
    )

    group = next(iter_temporal(tree, "MS", size=2))

    assert format_times(group["s2/image"].to_dataset()) == ["06-28", "07-23"]
    assert group.attrs == {"title": "monthly"}


def test_a_group_with_an_empty_bucket_raises_before_any_group_is_yielded():
    # August holds no observation; June-July is complete but comes first.
    groups = iter_temporal([build_tree()], "MS", size=2, missing="raise")

    with pytest.raises(ValueError, match=r"incomplete MS buckets \['2025-08-01'\]"):
        next(groups)


def test_a_composite_fills_the_buckets_a_raw_series_skips():
    scene = build_scene()
    monthly = scene.gs.composite("MS", "median", interpolation="linear")

    raw = list(iter_temporal([scene], "MS", size=5))
    filled = list(iter_temporal([monthly], "MS", size=5, missing="raise"))

    assert raw == []
    assert [format_times(group) for group in filled] == [
        ["06-01", "07-01", "08-01", "09-01", "10-01"]
    ]


def test_weekly_buckets_close_on_sunday_in_every_sensor():
    s2 = build_raster(times=2).assign_coords(
        time=pd.DatetimeIndex(["2025-06-02", "2025-06-09"])  # Mondays
    )
    s1 = build_raster(times=2).assign_coords(
        time=pd.DatetimeIndex(["2025-06-08", "2025-06-12"])  # Sunday, Thursday
    )
    tree = xr.DataTree.from_dict({"s2": s2, "s1": s1})

    groups = list(iter_temporal(tree, "W"))

    assert [format_times(group["s2"]) for group in groups] == ["06-02", "06-09"]
    assert [format_times(group["s1"]) for group in groups] == ["06-08", "06-12"]


def test_named_inputs_share_the_origin_of_multiday_buckets():
    optical = build_scene(times=pd.to_datetime(["2025-01-02", "2025-01-09"]))
    radar = build_scene(times=pd.to_datetime(["2025-01-03", "2025-01-10"]))

    groups = list(iter_temporal({"s2": optical, "s1": radar}, "7D", size=2))

    assert len(groups) == 1
    assert format_times(groups[0]["s1"]) == ["01-03", "01-10"]


def test_two_month_buckets_align_sensors_starting_in_different_months():
    optical = build_scene(times=pd.to_datetime(["2025-01-15", "2025-03-15"]))
    radar = build_scene(times=pd.to_datetime(["2025-02-10", "2025-04-10"]))

    (group,) = iter_temporal({"s2": optical, "s1": radar}, "2MS", size=2)

    assert format_times(group["s2"]) == ["01-15", "03-15"]
    assert format_times(group["s1"]) == ["02-10", "04-10"]


def test_stacking_monthly_predictions_preserves_one_grid_without_reading_pixels():
    june, july, *_ = iter_temporal(build_scene(), "MS")
    timespans = [june.gs.timespan, july.gs.timespan]

    with dask.config.set(scheduler=_refuse):
        stacked = stack_temporal([june, july], timespans)

        for other in (
            july.assign_coords(x=july.x + 10),
            july.odc.assign_crs("EPSG:32748"),
            july.rename(y="latitude", x="longitude"),
        ):
            with pytest.raises(RasterValidationError, match="same grid"):
                stack_temporal([june, other], timespans)

    assert stacked.gs.geobox == june.gs.geobox
    assert format_times(stacked) == ["06-28", "07-23"]


def test_one_missing_timespan_cannot_discard_other_results():
    june, july, *_ = iter_temporal(build_scene(), "MS")
    with pytest.raises(ValueError, match="timeless"):
        stack_temporal([june, july], [None])
