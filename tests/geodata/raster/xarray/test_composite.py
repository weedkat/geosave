"""Calendar reductions on named variables and labelled multiband arrays."""

import dask.config
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from geosave.errors import RasterValidationError
from geosave.utils.timespan import Timespan
from tests.geodata.conftest import _refuse, build_raster
from tests.geodata.raster.scene import build_scene


def test_first_uses_one_complete_date_per_pixel_in_both_representations():
    scene = build_scene(
        times=pd.to_datetime(["2025-01-03", "2025-01-15", "2025-03-01"])
    )
    scene["nir"] = scene.nir.where(scene.red != 0)
    static = scene.red.isel(time=0, drop=True).rename("height")
    observed = scene.assign(
        platform=("time", ["S2A", "S2B", "S2A"]),
        cloud_cover=("time", [np.nan, 10.0, 20.0]),
        station=4,
        height=static,
    )
    with dask.config.set(scheduler=_refuse):
        monthly = observed.gs.composite("MS", "first")
        image = scene.to_dataarray("band").gs.composite("MS", "first")

    xr.testing.assert_identical(monthly.height, static)
    assert set(monthly.data_vars) == {"red", "nir", "station", "height"}
    assert monthly.station.item() == 4
    np.testing.assert_allclose(monthly.red[:, 0, 0], [100, np.nan, 200])
    np.testing.assert_allclose(monthly.nir[:, 0, 0], [100.5, np.nan, 200.5])
    for name in ("red", "nir"):
        xr.testing.assert_allclose(image.sel(band=name, drop=True), monthly[name])
    assert monthly.red.attrs["cell_methods"] == "time: point"


def test_composite_reduces_decoded_measurements_and_replaces_their_periods():
    scene = build_raster(times=2, packed=True).chunk(time=1)
    scene.red.attrs.update(cell_methods="area: mean", units="m")

    with dask.config.set(scheduler=_refuse):
        with pytest.raises(RasterValidationError, match="mask_and_scale"):
            scene.gs.composite("MS", "sum")
        decoded = scene.gs.mask_and_scale()
        total = decoded.gs.composite("MS", "sum", min_count=1)
        variance = decoded.red.gs.composite("MS", "var")

    np.testing.assert_allclose(total.red[0, 0, 0], 0.2)
    assert np.isnan(total.red[0, 1, 1].compute())
    assert total.red.gs.cell_methods == "area: mean time: sum"
    assert total.red.attrs["units"] == "m"
    assert "units" not in variance.attrs
    for composite in (total, total.red, variance):
        assert composite.start_datetime.item() == pd.Timestamp("2025-06-01").value
        assert composite.gs.timespan == Timespan.parse("2025-06")


@pytest.mark.parametrize(
    ("freq", "label", "origin", "expected"),
    [
        ("MS", None, "start_day", ["2025-06-01", "2025-07-01"]),
        ("ME", None, "start_day", ["2025-06-01", "2025-07-01"]),
        ("W", "right", "start_day", ["2025-05-26", "2025-06-02"]),
        ("10D", None, "end_day", ["2025-05-23", "2025-06-02"]),
    ],
)
def test_composite_periods_enclose_the_interval_behind_each_label(
    freq, label, origin, expected
):
    scene = build_raster(times=2).rename(time="acquired")

    result = scene.gs.composite(
        freq, "mean", dim="acquired", label=label, origin=origin
    )

    edges = np.array(expected, dtype="datetime64[ns]")
    assert result.start_datetime.dims == ("acquired",)
    assert result.start_datetime.values[0] == edges[0]
    assert result.end_datetime.values[0] == edges[1] - np.timedelta64(1, "us")
    assert edges[0] <= scene.acquired.values[0] < edges[1]


def test_class_ids_allow_selection_but_reject_numeric_reduction_and_interpolation():
    classes = build_raster(times=2).red
    classes.gs.class_map = {0: "water", 1000: "land"}
    selected = classes.gs.composite("MS", "last")
    assert selected.dtype == classes.dtype
    assert selected.gs.class_map == classes.gs.class_map

    with pytest.raises(RasterValidationError, match="class IDs"):
        classes.gs.composite("MS", "mean")
    with pytest.raises(RasterValidationError, match="class IDs"):
        classes.gs.composite("MS", "first", interpolation="linear")
