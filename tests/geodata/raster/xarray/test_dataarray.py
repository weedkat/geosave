"""Classes, vector conversion and storage of one band."""

import dask.config
import numpy as np
import pytest
import xarray as xr
from dask.delayed import Delayed
from upath import UPath

from geosave.geodata.io.openers import open_raster
from tests.geodata.conftest import _refuse, build_raster


def test_remapping_retires_the_old_legend_and_nodata() -> None:
    source = xr.DataArray(np.array([[10, 20, 30, 0]], "uint8"), dims=("y", "x"))
    source.gs.nodata = 0
    source.gs.class_map = {10: "trees", 20: "grass", 30: "water"}

    target = source.gs.remap({0: 255, 10: 1, 20: 1, 30: 0})

    np.testing.assert_array_equal(target, [[1, 1, 0, 255]])
    assert target.dtype == np.uint8
    assert target.gs.class_map is None
    assert target.gs.nodata is None
    assert source.gs.class_map == {10: "trees", 20: "grass", 30: "water"}
    assert source.gs.nodata == 0


def test_remapping_refuses_an_id_missing_from_the_mapping() -> None:
    source = xr.DataArray(np.array([[10, 20]], "uint8"), dims=("y", "x"))
    with pytest.raises(ValueError, match="20"):
        source.gs.remap({10: 1})

    with dask.config.set(scheduler=_refuse):
        lazy = source.chunk().gs.remap({10: 1})
    with pytest.raises(ValueError, match="20"):
        lazy.compute()


def test_remapped_labels_vectorize_into_named_regions() -> None:
    source = build_raster(times=1, nodata=0).isel(time=0).chunk()
    with dask.config.set(scheduler=_refuse):
        labels = source.red.gs.remap({0: 255, 1000: 1, 2000: 1, 3000: 2})
        labels.gs.nodata = 255
        labels.gs.class_map = {1: "trees", 2: "water"}

    regions = labels.gs.vectorize(value_name="class_id").set_index("class_id")

    assert regions.crs == source.gs.crs
    assert regions.class_name.to_dict() == {1: "trees", 2: "water"}
    assert regions.area.to_dict() == {1: 200.0, 2: 100.0}
    assert (regions.datetime == source.time.values).all()


def test_vectorize_leaves_out_pixels_replaced_with_nodata() -> None:
    red = build_raster(nodata=0).red

    regions = red.where(red < 3000, red.gs.nodata).gs.vectorize()

    assert sorted(regions.value) == [1000, 2000]


@pytest.mark.parametrize(
    ("method", "suffix"), [("to_zarr", ".zarr"), ("to_netcdf", ".nc")]
)
def test_band_store_returns_native_path_after_deferred_write(tmp_path, method, suffix):
    band = build_raster(times=2).red
    destination = tmp_path / f"red{suffix}"

    pending = getattr(band.gs, method)(destination, compute=False)
    assert isinstance(pending, Delayed)
    assert not destination.exists()

    saved = pending.compute()
    assert isinstance(saved, UPath)
    assert saved == destination
    with open_raster(saved) as restored:
        np.testing.assert_array_equal(restored.red, band)
        assert restored.gs.geobox == band.gs.geobox
