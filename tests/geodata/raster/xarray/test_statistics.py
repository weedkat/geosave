import dask.array as da
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from dask.delayed import delayed

import geosave as gs


def test_statistics_compute_shared_band_sources_once():
    reads = []

    @delayed
    def pixels():
        reads.append(1)
        return np.array([[0.0, 1.0, 3.0], [0.0, 10.0, 20.0]])

    values = da.from_delayed(pixels(), shape=(2, 3), dtype="float64")
    source = xr.Dataset(
        {
            "red": xr.DataArray(values[:1], dims=("y", "x"), attrs={"_FillValue": 0}),
            "nir": xr.DataArray(values[1:], dims=("y", "x"), attrs={"_FillValue": 0}),
        }
    )

    table = gs.raster_stats(source)

    assert reads == [1]
    assert isinstance(table, pd.DataFrame)
    assert list(table.index) == ["red", "nir"]
    assert table.loc["red", "mean"] == 2.0
    assert table.loc["nir", "mean"] == 15.0
    assert table.loc["nir", "valid_percent"] == pytest.approx(200 / 3)


def test_statistics_pool_the_pixels_of_rasters_of_different_sizes():
    small = xr.Dataset({"red": (("y", "x"), [[1.0, 3.0]])})
    large = xr.Dataset({"red": (("y", "x"), [[5.0, 7.0, 9.0], [11.0, 13.0, 15.0]])})

    table = gs.raster_stats([small, large])

    pooled = np.array([1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0])
    assert table.loc["red", "minimum"] == 1.0
    assert table.loc["red", "maximum"] == 15.0
    assert table.loc["red", "mean"] == pytest.approx(pooled.mean())
    assert table.loc["red", "stddev"] == pytest.approx(pooled.std())
    assert table.loc["red", "valid_percent"] == 100.0


def _labels(values):
    band = xr.DataArray(np.array(values, dtype="uint8"), dims=("y", "x"))
    band.gs.class_map = {0: "water", 1: "trees", 2: "crops"}
    band.gs.nodata = 255
    return band


def test_class_percent_pool_tiles_and_exclude_nodata():
    first = _labels([[0, 0], [1, 255]])
    second = _labels([[1, 2, 255, 255]])

    percent = gs.class_percent([first, second])

    assert list(percent.index) == ["water", "trees", "crops"]
    assert percent["water"] == pytest.approx(100 * 2 / 5)
    assert percent["trees"] == pytest.approx(100 * 2 / 5)
    assert percent["crops"] == pytest.approx(100 * 1 / 5)
