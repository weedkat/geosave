"""xarray opens GeoSave rasters and stacks by engine name."""

from __future__ import annotations

from pathlib import Path

import dask.array as da
import dask.config
import numpy as np
import pytest
import xarray as xr
from xarray.backends import list_engines

from geosave.geodata.io.openers import open_raster_tree
from tests.conftest import build_tree
from tests.geodata.conftest import build_raster


def _refuse(*args, **kwargs):
    raise AssertionError("pixels were computed")


def test_the_engine_stays_lazy_and_forwards_reader_options(tmp_path: Path) -> None:
    path = build_raster(times=2, packed=True).gs.to_zarr(tmp_path / "scene.zarr")

    with dask.config.set(scheduler=_refuse):
        lazy = xr.open_dataset(path, engine="geosave", chunks={})
        decoded = xr.open_dataset(path, engine="geosave", mask_and_scale=True)

    assert isinstance(lazy.red.data, da.Array)
    assert lazy.red.dtype == "uint16"
    assert decoded.red.dtype.kind == "f"
    lazy.close()
    decoded.close()


@pytest.mark.parametrize("suffix", [".zarr", ".nc"])
def test_the_engine_opens_a_tree_as_a_tree(tmp_path: Path, suffix: str) -> None:
    sample = build_tree(
        {"optical": build_raster(times=2), "dem": build_raster(times=1)}
    )
    writer = sample.gs.to_zarr if suffix == ".zarr" else sample.gs.to_netcdf
    store = writer(tmp_path / f"s0{suffix}")

    with xr.open_datatree(store, engine="geosave") as opened:
        with open_raster_tree(store) as expected:
            assert opened.identical(expected)
        assert sorted(opened.children) == ["dem", "optical"]

    with xr.open_datatree(store, engine="geosave", drop_variables="nir") as opened:
        for group in ("dem", "optical"):
            assert list(opened[group].data_vars) == ["red"]


@pytest.mark.parametrize("suffix", [".zarr", ".nc"])
def test_the_engine_opens_one_group_as_a_dataset(tmp_path, suffix):
    source = build_raster(times=2)
    sample = build_tree({"scene": source})
    writer = sample.gs.to_zarr if suffix == ".zarr" else sample.gs.to_netcdf
    store = writer(tmp_path / f"archive{suffix}")

    with xr.open_dataset(store, engine="geosave", group="scene") as opened:
        xr.testing.assert_equal(opened, source)
    with xr.open_dataset(store, engine="geosave") as root:
        assert not root.data_vars


def test_the_engine_opens_a_banded_file_as_a_root_only_tree(tmp_path):
    source = build_raster()
    path = source.gs.to_cog(tmp_path / "scene.tif")

    with xr.open_datatree(path, engine="geosave") as opened:
        assert opened.groups == ("/",)
        assert opened.to_dataset().gs.geobox == source.gs.geobox
        np.testing.assert_array_equal(opened.to_dataset().red, source.red)

    for opener in (xr.open_dataset, xr.open_datatree):
        with pytest.raises(ValueError, match="group is only supported"):
            opener(path, engine="geosave", group="scene")


@pytest.mark.parametrize(
    "writer, suffix", [("to_cog", ".tif"), ("to_netcdf", ".nc"), ("to_zarr", ".zarr")]
)
def test_engine_drops_named_bands_in_datasets_and_trees(tmp_path, writer, suffix):
    scene = build_raster()
    path = getattr(scene.gs, writer)(tmp_path / f"bands{suffix}")

    with xr.open_dataset(path, engine="geosave", drop_variables="nir") as raster:
        assert list(raster.data_vars) == ["red"]
        np.testing.assert_array_equal(raster.red, scene.red)

    with xr.open_datatree(path, engine="geosave", drop_variables="nir") as tree:
        assert list(tree.data_vars) == ["red"]
        np.testing.assert_array_equal(tree.to_dataset().red, scene.red)


def test_the_registered_engine_requires_explicit_selection(tmp_path: Path) -> None:
    path = tmp_path / "scene.nc"
    xr.Dataset({"red": (("y", "x"), [[1]])}).to_netcdf(path)

    with xr.open_dataset(path) as opened:
        assert opened.encoding.get("engine") != "geosave"
    assert not list_engines()["geosave"].guess_can_open(path)
