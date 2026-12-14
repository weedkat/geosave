from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from geosave.geodata.io import open_netcdf

from tests.conftest import build_dataset as build_raster
from tests.geodata.conftest import geobox

OBSERVED = np.array(["2024-01-05", "2024-01-20", "2024-03-08"], "datetime64[ns]")


def series(
    *values: int, nodata: int | None = None, dtype: str = "uint16"
) -> xr.Dataset:
    """Build a raster whose every pixel reads `values[i]` at `OBSERVED[i]`."""
    box = geobox(shape=(2, 2))
    pixels = np.stack([np.full(box.shape, value, dtype) for value in values])
    return build_raster(
        {"red": (("time", "y", "x"), pixels)},
        box,
        time=OBSERVED,
        nodata=nodata,
    )


def _cells(raster) -> list[tuple[str, str]]:
    """Read each cell as day strings."""
    starts = raster.start_datetime.values.astype("datetime64[D]").astype(str)
    ends = raster.end_datetime.values.astype("datetime64[D]").astype(str)
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def test_a_composite_cell_is_its_month_end_bin() -> None:
    monthly = series(100, 900, 500).gs.mask_and_scale().gs.composite("ME", "median")

    # "ME" labels each month by its last day and closes bins on the right.
    assert monthly.time.values.astype("datetime64[D]").astype(str).tolist() == [
        "2024-01-31",
        "2024-02-29",
        "2024-03-31",
    ]
    assert _cells(monthly) == [
        ("2023-12-31", "2024-01-31"),
        ("2024-01-31", "2024-02-29"),
        ("2024-02-29", "2024-03-31"),
    ]


def test_a_composite_of_composites_states_the_outer_bin() -> None:
    quarterly = (
        series(100, 900, 500)
        .gs.mask_and_scale()
        .gs.composite("MS", "max")
        .gs.mask_and_scale()
        .gs.composite("QS", "max")
    )

    assert _cells(quarterly) == [("2024-01-01", "2024-04-01")]


def test_right_closed_composites_keep_the_observation_on_the_boundary():
    data = series(100, 900, 500).gs.mask_and_scale()

    result = data.gs.composite("10D", "mean", closed="right", label="right")

    # January 5 closes the first interval. January 20 belongs to the third.
    assert _cells(result)[:3] == [
        ("2023-12-26", "2024-01-05"),
        ("2024-01-05", "2024-01-15"),
        ("2024-01-15", "2024-01-25"),
    ]
    np.testing.assert_equal(result.red.values[:3, 0, 0], [100, np.nan, 900])


def _scenes_with_properties() -> xr.Dataset:
    scenes = series(100, 900, 500)
    return scenes.assign_coords(
        cloud=("time", [10.0, 20.0, 30.0], {"stac_property": "eo:cloud_cover"}),
        constellation=((), "s2", {"stac_property": "constellation"}),
    )


def test_composite_keeps_shared_properties_and_drops_per_scene_ones() -> None:
    monthly = _scenes_with_properties().gs.mask_and_scale().gs.composite("MS", "median")

    assert monthly.gs.stac_coords == {"constellation": "constellation"}
    assert monthly["constellation"].item() == "s2"


def test_class_composites_select_an_observation_without_ranking_codes() -> None:
    coded = series(4, 5, 4, dtype="uint8").gs.write_flags(
        {4: "veg", 5: "water"}, target=["red"]
    )

    newest_first = coded.isel(time=[1, 0]).gs.mask_and_scale()
    sampled = newest_first.gs.composite("MS", "first")

    assert sampled.red.dtype == coded.red.dtype
    assert sampled.red.values[0, 0, 0] == 4
    assert sampled.red.attrs["cell_methods"] == "time: point"

    with pytest.raises(ValueError, match="class IDs"):
        coded.gs.mask_and_scale().gs.composite("MS", "min")
    with pytest.raises(ValueError, match="class IDs"):
        coded.gs.composite("MS", "first", interpolation="linear")


def test_the_nodata_value_is_left_out_of_the_reduction() -> None:
    # January reads its nodata value and 900, so the month observed only 900.
    scene = series(0, 900, 500, nodata=0)

    assert (
        scene.gs.mask_and_scale().gs.composite("MS", "mean").red.values[0, 0, 0] == 900
    )


def monthly(*values: int) -> xr.Dataset:
    """Collapse `series` into monthly buckets, February observing none."""
    return series(*values).gs.mask_and_scale().gs.composite("MS", "median")


def test_a_bucket_observing_nothing_keeps_its_cell_and_absence() -> None:
    buckets = monthly(100, 100, 900)

    # resample cuts every bucket its cadence covers, so nothing is missing from
    # the axis; February keeps its cell and has no pixels.
    assert [str(label)[:7] for label in buckets.time.values] == [
        "2024-01",
        "2024-02",
        "2024-03",
    ]
    assert _cells(buckets)[1] == ("2024-02-01", "2024-03-01")
    assert bool(buckets.red.isel(time=1).isnull().all())


def test_composite_requires_explicit_decode_and_reduces_physical_values():
    from dask.callbacks import Callback

    source = series(1, 3, 5).chunk(time=1)
    source.red.attrs.update(
        scale_factor=2.0,
        add_offset=10.0,
        units="m",
        standard_name="height",
        cell_methods="area: mean",
    )
    data = source
    with Callback(pretask=lambda *_: pytest.fail("read pixels during validation")):
        with pytest.raises(ValueError, match="mask_and_scale"):
            data.gs.composite("MS", "sum")

    decoded = data.gs.mask_and_scale()
    for method, expected in (("sum", 28.0), ("std", 2.0), ("var", 4.0)):
        with Callback(pretask=lambda *_: pytest.fail("read pixels during reduction")):
            result = decoded.gs.composite("MS", method)
        variable = result.red
        assert variable.isel(time=0).compute().values[0, 0] == expected
        assert variable.encoding == {}
        assert variable.attrs["cell_methods"].startswith("area: mean time: ")
        assert variable.attrs["standard_name"] == "height"
        if method == "var":
            assert "units" not in variable.attrs
        else:
            assert variable.attrs["units"] == "m"


def test_composite_band_roundtrips_observation_coordinates(tmp_path):
    source = _scenes_with_properties().gs.composite("MS", "mean")
    band = source.red
    path = tmp_path / "monthly.nc"
    band.gs.to_netcdf(path)
    with open_netcdf(path) as stored:
        restored = stored.red
        xr.testing.assert_allclose(restored, band)
        assert restored.gs.stac_coords == band.gs.stac_coords
        assert restored.gs.timespan == band.gs.timespan
        assert restored.gs.crs == band.gs.crs


def test_composite_interpolates_pixel_gaps_lazily():
    from dask.callbacks import Callback

    data = series(1, 3, 9, dtype="float32")
    data.red.values[0, 0, 0] = np.nan
    data.red.values[1, 0, 0] = np.nan
    data = data.chunk({"time": 1})
    tasks = []
    with Callback(pretask=lambda *args: tasks.append(args)):
        result = data.gs.composite("MS", "mean", interpolation="linear")
    assert not tasks
    native = data.resample(time="MS").mean(keep_attrs=True)
    expected = native.chunk(time=-1).interpolate_na(dim="time", method="linear")
    actual = result.red
    np.testing.assert_allclose(actual.compute(), expected.red.compute(), equal_nan=True)
    assert np.isnan(actual.isel(time=0, y=0, x=0).compute())
    assert np.isfinite(actual.isel(time=1, y=1, x=1).compute())
    assert result.start_datetime.values[1] == np.datetime64("2024-02-01", "ns")
    assert actual.attrs["cell_methods"] == "time: mean"


def test_input_cells_are_replaced_not_reduced():
    data = series(1, 3, 9, dtype="float32")
    data = data.assign_coords(
        start_datetime=("time", OBSERVED - np.timedelta64(1, "D")),
        end_datetime=("time", OBSERVED + np.timedelta64(1, "D")),
    )
    result = data.gs.composite("MS", "mean")

    assert _cells(result) == [
        ("2024-01-01", "2024-02-01"),
        ("2024-02-01", "2024-03-01"),
        ("2024-03-01", "2024-04-01"),
    ]


def test_sum_can_require_an_observation_without_changing_default_totals():
    scene = series(0, 0, 5, nodata=0).gs.mask_and_scale().chunk(time=1)
    default = scene.gs.composite("MS", "sum")
    observed = scene.gs.composite("MS", "sum", min_count=1)

    assert default.red[0, 0, 0].compute().item() == 0
    np.testing.assert_allclose(observed.red[:, 0, 0], [np.nan, np.nan, 5])


def test_first_uses_one_date_for_a_dataset_and_its_stacked_bands():
    scene = series(1, 2, 3, dtype="float32")
    scene["nir"] = (scene.red + 10).where(scene.red != 1)
    scene = scene.chunk(time=1)
    stacked = scene.gs.to_array()
    static = scene.red.isel(time=0, drop=True).rename("height")

    monthly = scene.assign(height=static).gs.composite("MS", "first")
    channels = stacked.gs.composite("MS", "first")
    np.testing.assert_allclose(monthly.red[:, 0, 0], [2, np.nan, 3])
    np.testing.assert_allclose(monthly.nir[:, 0, 0], [12, np.nan, 13])
    xr.testing.assert_identical(monthly.height, static)
    xr.testing.assert_allclose(channels.sel(band="red", drop=True), monthly.red)
    xr.testing.assert_allclose(channels.sel(band="nir", drop=True), monthly.nir)

    # A statistical reducer can use every measurement available in each band.
    means = scene.gs.composite("MS", "mean")
    np.testing.assert_allclose(means.red[0], 1.5)
    np.testing.assert_allclose(means.nir[0], 12)
