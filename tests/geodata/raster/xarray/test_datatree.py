"""Storage of scenes on different grids as one tree."""

import numpy as np
import pytest
import xarray as xr
from dask.callbacks import Callback
from dask.delayed import Delayed

from geosave.geodata.io import storage
from geosave.geodata.io.openers import open_raster_tree
from tests.conftest import build_tree
from tests.geodata.conftest import build_raster


@pytest.mark.parametrize("method,suffix", [("to_netcdf", ".nc"), ("to_zarr", ".zarr")])
def test_tree_store_keeps_each_scene_on_its_own_grid_and_attrs(
    tmp_path, method, suffix
):
    scene = build_raster(times=2)
    scene.gs.title = "Observation"
    scene.red.gs.units = "1"
    label = build_raster(crs="EPSG:32750")[["nir"]]
    tree = xr.DataTree.from_dict({"s2/image": scene, "s2/label": label})

    path = getattr(tree.gs, method)(tmp_path / f"grouped{suffix}")

    with open_raster_tree(path) as restored:
        for name, source in (("s2/image", scene), ("s2/label", label)):
            node = restored[name].to_dataset()
            xr.testing.assert_identical(node, source)
            assert node.gs.geobox == source.gs.geobox


@pytest.mark.integration
def test_a_tree_round_trips_through_a_upath_carrying_its_options(remote) -> None:
    prefix, options = remote
    folder = storage.create_upath(f"{prefix}/s0", options)
    sample = build_tree(
        {"optical": build_raster(times=2), "label": build_raster(times=1)}
    )

    saved = sample.gs.to_zarr(folder / "scene.zarr")

    with open_raster_tree(saved) as opened:
        assert tuple(opened.children) == ("optical", "label")


@pytest.mark.parametrize("method,suffix", [("to_netcdf", ".nc"), ("to_zarr", ".zarr")])
def test_a_deferred_write_computes_to_the_eager_result(tmp_path, method, suffix):
    source = build_raster().chunk({"y": 1, "x": 1})
    tree = xr.DataTree.from_dict({"image": source, "label": source})
    tasks = []
    with Callback(pretask=lambda key, graph, state: tasks.append(key)):
        pending = getattr(tree.gs, method)(tmp_path / f"scene{suffix}", compute=False)
    assert tasks == []
    assert isinstance(pending, Delayed)
    assert list(tmp_path.iterdir()) == []

    saved = pending.compute()

    assert saved == tmp_path / f"scene{suffix}"
    with open_raster_tree(saved) as restored:
        np.testing.assert_array_equal(
            restored["label"].to_dataset().red, tree["label"].to_dataset().red
        )
