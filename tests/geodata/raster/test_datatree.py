from __future__ import annotations

import dask.config
from dask.local import get_sync
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from geosave.errors import RasterValidationError
from geosave.geodata.io.openers import open_raster_tree
from geosave.geodata.raster.context.readers import read_context
from geosave.geodata.raster.utils.tensor import as_tensors
from geosave.geodata.raster.context.spatial import (
    read_centroid,
    read_epsg_code,
    read_transform,
)
from geosave.geodata.utils import storage
from tests.conftest import build_tree
from tests.geodata.conftest import (
    _refuse,
    build_raster,
)


def test_to_dataset_inherits_coordinates_and_attrs_without_reading_pixels():
    scene = build_raster(times=2).chunk()
    scene.red.attrs["long_name"] = "Red"
    scene.red.encoding["dtype"] = "uint16"

    shared = xr.Dataset(coords=scene.coords).assign_coords(platform="sentinel-2")
    shared.platform.attrs["stac_property"] = "platform"
    shared.attrs = {"license": "root-license", "institution": "Survey"}

    pixels = scene[["red"]].drop_vars(list(scene.coords))
    pixels.attrs = {"title": "Reflectance"}
    pixels.encoding["source"] = "memory"

    tree = xr.DataTree.from_dict(
        {
            "/": shared,
            "s2": xr.Dataset(attrs={"license": "CC-BY-4.0", "title": "Source"}),
            "s2/image": pixels,
        }
    )
    node = tree["s2/image"]
    assert isinstance(node, xr.DataTree)
    before = tree.copy(deep=False)

    with dask.config.set(scheduler=_refuse):
        raster = node.gs.to_dataset()

    assert raster.attrs == {
        "license": "CC-BY-4.0",
        "institution": "Survey",
        "title": "Reflectance",
    }
    assert raster.gs.geobox == scene.gs.geobox
    xr.testing.assert_identical(raster.time.variable, scene.time.variable)
    assert raster.platform.item() == "sentinel-2"
    assert raster.platform.attrs == {"stac_property": "platform"}
    assert raster.red.data is node["red"].data
    assert raster.red.attrs == scene.red.attrs
    assert raster.red.encoding == scene.red.encoding
    assert raster.encoding == pixels.encoding

    assert node.to_dataset(inherit="all_coords").attrs == {"title": "Reflectance"}
    xr.testing.assert_identical(tree, before)


def test_grouped_dataset_merges_back_without_reading_or_casting_pixels():
    source = build_raster(times=2).chunk()
    source.attrs = {"title": "Source"}
    source["nir"] = source.nir.astype("float32")
    source.red.attrs["units"] = "1"
    source.nir.attrs["units"] = "m"
    source.red.encoding["scale_factor"] = 0.1
    tree = source.gs.to_tree("s2", groups={"red": ["red"], "nir": ["nir"]})
    before = tree.copy(deep=False)

    with dask.config.set(scheduler=_refuse):
        merged = tree["s2"].gs.merge()

    assert merged.name == "s2"
    assert not merged.children
    xr.testing.assert_identical(merged.gs.to_dataset(), source)
    assert merged["red"].data is source.red.data
    assert merged["nir"].dtype == source.nir.dtype
    assert merged["red"].encoding == source.red.encoding
    xr.testing.assert_identical(tree, before)


def test_dimension_split_and_concat_preserve_repeated_positions_and_static_data():
    source = build_raster(times=2).chunk()
    source = source.assign_coords(cloud=("time", [10, 20]))
    source = source.assign_coords(time=source.time.isel(time=[0, 0]).values)
    source["height"] = source.red.isel(time=0, drop=True)
    source.attrs["title"] = "Observation series"
    source.red.encoding["dtype"] = "uint16"
    root = source.gs.to_tree("s2")

    with dask.config.set(scheduler=_refuse):
        split = root["s2"].gs.split(dim="time", names=["first", "second"])

    assert list(split.children) == ["static", "time"]
    assert not split.coords
    assert not split["time"].coords
    assert "time" not in split["static"].gs.to_dataset().coords
    assert "cloud" not in split["static"].gs.to_dataset().coords
    assert list(split["time"].children) == ["first", "second"]
    assert split["time/first"].gs.to_dataset().time.ndim == 0
    assert split["time/second"].gs.to_dataset().cloud.item() == 20
    assert set(split["time/first"].data_vars) == {"red", "nir"}

    with dask.config.set(scheduler=_refuse):
        split["time"] = split["time"].gs.concat(dim="time")
        rebuilt = split.gs.merge().gs.to_dataset()

    xr.testing.assert_identical(rebuilt, source)
    assert rebuilt.height.dims == ("y", "x")
    assert rebuilt.red.encoding == source.red.encoding
    assert root["s2"].gs.to_dataset().red.data is source.red.data


@pytest.mark.parametrize("method,suffix", [("to_netcdf", ".nc"), ("to_zarr", ".zarr")])
def test_grouped_tree_store_preserves_metadata_ownership_and_merge(
    tmp_path, method, suffix
):
    source = build_raster(times=2)
    source.attrs = {"title": "Observation"}
    source.red.attrs["units"] = "1"
    tree = source.gs.to_tree("s2", groups={"red": ["red"], "nir": ["nir"]})

    path = getattr(tree.gs, method)(tmp_path / f"grouped{suffix}")

    with open_raster_tree(path) as restored:
        assert restored["s2"].attrs == source.attrs
        assert restored["s2/red"].attrs == {}
        raster = restored["s2"].gs.merge().gs.to_dataset()
        xr.testing.assert_identical(raster, source)
        assert raster.gs.geobox == source.gs.geobox


def test_grid_validation_names_the_invalid_leaf_and_explains_the_fix():
    scene = build_raster()
    tree = xr.DataTree.from_dict({"placed": scene})
    tree.gs.validate()

    pixels = xr.Dataset({"red": (("row", "col"), np.ones((2, 2)))})
    tree["nested/pixels"] = xr.DataTree(pixels)

    with pytest.raises(RasterValidationError, match="y/x") as caught:
        tree.gs.validate()

    assert caught.value.path == "nested/pixels"


def test_a_tree_timespan_covers_every_dated_leaf_on_its_own_timeline():
    early = build_raster(times=2)
    late = build_raster(times=1).assign_coords(time=[pd.Timestamp("2031-01-01")])
    static = build_raster()
    tree = build_tree({"early": early, "late": late, "static": static})

    start, _ = early.gs.timespan
    assert tree.gs.timespan == (start, pd.Timestamp("2031-01-01").to_pydatetime())
    assert build_tree({"static": static}).gs.timespan is None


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


@pytest.mark.parametrize("method", ["to_netcdf", "to_zarr"])
def test_a_deferred_write_computes_to_the_eager_result(tmp_path, method):
    from dask.delayed import Delayed

    from dask.callbacks import Callback

    source = build_raster().chunk({"y": 1, "x": 1})
    tree = xr.DataTree.from_dict({"image": source, "label": source})
    suffix = ".nc" if method == "to_netcdf" else ".zarr"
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
            restored["label"].to_dataset().red,
            tree["label"].to_dataset().red,
        )


def build_stac_catalog():
    """Two Items of one collection, each with a 10 m and a 20 m asset, plus a timeless DEM."""
    from tests.conftest import build_dataset
    from tests.geodata.conftest import geobox as make_geobox

    fine = make_geobox(shape=(4, 4))
    coarse = fine.zoom_out(2)
    nodes = {"s2": xr.Dataset(attrs={"title": "s2"})}
    for day, value in (("2025-06-01", 1.0), ("2025-06-06", 2.0)):
        when = np.datetime64(day, "ns")
        nodes[f"s2/{day}"] = xr.Dataset(coords={"time": when})
        nodes[f"s2/{day}/B04"] = build_dataset(
            {"B04": (("y", "x"), np.full((4, 4), value))}, fine
        )
        nodes[f"s2/{day}/B11"] = build_dataset(
            {"B11": (("y", "x"), np.full((2, 2), value))}, coarse
        )
    height = build_dataset({"height": (("y", "x"), np.zeros((4, 4)))}, fine)
    nodes["dem/cop/height"] = height
    return xr.DataTree.from_dict(nodes)


def test_an_item_merges_its_assets_and_keeps_its_time_scalar():
    tree = build_stac_catalog()
    grid = tree["s2/2025-06-01/B04"].gs.to_dataset().gs.geobox

    item = tree.gs.reproject(grid)["s2/2025-06-01"]
    assets = []
    for leaf in item.leaves:
        assets.append(leaf.to_dataset(inherit="all_coords"))
    dataset = xr.merge(assets, join="exact")

    assert set(dataset.data_vars) == {"B04", "B11"}
    assert dataset.time.ndim == 0
    assert dataset.gs.geobox == grid


def test_reproject_moves_every_leaf_lazily():
    tree = build_stac_catalog().chunk()
    grid = tree["s2/2025-06-01/B11"].gs.to_dataset().gs.geobox

    with dask.config.set(scheduler=_refuse):
        moved = tree.gs.reproject(grid)

    for leaf in moved.leaves:
        assert leaf.to_dataset(inherit="all_coords").gs.geobox == grid
    assert moved["s2"].attrs == {"title": "s2"}


def test_composite_reduces_each_dated_node_on_its_own_timeline_lazily():
    optical = build_raster(times=3).astype("float32")
    radar = optical.isel(time=[0, 2]).assign_coords(
        time=pd.to_datetime(["2025-06-02", "2025-07-02"])
    )
    labels = build_raster()[["red"]].rename(red="cover")
    tree = xr.DataTree.from_dict(
        {"s2": optical.chunk(), "s1": radar.chunk(), "labels": labels}
    )

    with dask.config.set(scheduler=_refuse):
        monthly = tree.gs.composite("MS", "median")

    assert (
        monthly["s2"].time.values.tolist()
        == pd.to_datetime(["2025-06-01"]).values.tolist()
    )
    assert monthly["s1"].time.size == 2
    xr.testing.assert_identical(monthly["labels"].to_dataset(), labels)
    expected = optical.gs.composite("MS", "median")
    xr.testing.assert_allclose(monthly["s2"].to_dataset().compute(), expected.compute())


def test_mask_and_scale_decodes_each_packed_node_lazily():
    packed = build_raster(times=2, packed=True).chunk()
    codes = build_raster(times=2)[["red"]].rename(red="scl").chunk()
    tree = xr.DataTree.from_dict({"s2/reflectance": packed, "s2/quality": codes})
    tree["s2"].attrs["title"] = "s2"

    with dask.config.set(scheduler=_refuse):
        decoded = tree.gs.mask_and_scale()

    expected = packed.gs.mask_and_scale()
    xr.testing.assert_identical(decoded["s2/reflectance"].to_dataset(), expected)
    assert decoded["s2/quality"].scl.dtype == "uint16"
    assert decoded["s2"].attrs == {"title": "s2"}
    monthly = decoded.gs.composite("MS", "median")
    assert monthly["s2/reflectance"].red.dtype == expected.red.dtype


def test_a_reprojected_tree_chips_every_leaf_by_one_window():
    tree = build_stac_catalog()
    moved = tree.gs.reproject(tree["s2/2025-06-01/B04"].gs.to_dataset().gs.geobox)

    chip = moved.isel(y=slice(0, 2), x=slice(0, 2))

    for leaf in chip.leaves:
        assert leaf.to_dataset(inherit="all_coords")[leaf.name].shape == (2, 2)
    times = chip["s2/2025-06-06"].to_dataset(inherit=False).time.values
    assert times == np.datetime64("2025-06-06")


def test_tree_pixels_and_context_reconstruct_the_grid():
    torch = pytest.importorskip("torch")
    from affine import Affine
    from odc.geo.geobox import GeoBox

    scene = build_raster(times=2).astype("float32")
    mask = (build_raster()[["red"]] > 1500).astype("uint8").rename(red="cover")
    tree = xr.DataTree.from_dict({"image": scene, "label": mask})

    pixels = tree.gs.to_tensor()
    readers = {"transform": read_transform, "epsg_code": read_epsg_code}
    context = as_tensors(read_context(tree, readers))

    assert list(pixels) == ["image", "label"]
    assert list(context) == ["transform", "epsg_code"]
    assert pixels["image"].shape == (2, 2, 2, 2)
    assert pixels["image"].dtype == torch.float32
    assert pixels["label"].shape == (1, 2, 2)
    assert pixels["label"].dtype == torch.uint8
    assert context["epsg_code"].dtype == torch.int64
    assert context["epsg_code"].item() == 32749
    grid = GeoBox(
        pixels["image"].shape[-2:],
        Affine(*context["transform"].tolist()),
        int(context["epsg_code"]),
    )
    assert grid == scene.gs.geobox

    batch = torch.utils.data.default_collate([context, context])
    assert batch["transform"].shape == (2, 6)
    assert batch["epsg_code"].tolist() == [32749, 32749]


def test_a_tree_reads_pixels_by_node_path_and_context_by_key():
    from geosave.geodata.raster.context.temporal import read_week

    scene = build_raster(times=2).astype("float32")
    mask = (build_raster()[["red"]] > 1500).astype("uint8").rename(red="cover")
    tree = xr.DataTree.from_dict({"image": scene, "label": mask})

    pixels = tree.gs.to_numpy()
    context = read_context(tree, {"latlon": read_centroid, "week": read_week})

    assert list(pixels) == ["image", "label"]
    assert list(context) == ["latlon", "week"]
    image = scene.gs.to_numpy()
    label = mask.gs.to_numpy()
    np.testing.assert_array_equal(pixels["image"], image)
    np.testing.assert_array_equal(pixels["label"], label)
    np.testing.assert_array_equal(context["latlon"], read_centroid(tree))
    assert context["week"].shape == (2,)


def test_a_tree_sample_reads_its_nodes_in_one_computation():
    scene = build_raster(times=2).chunk()
    tree = xr.DataTree.from_dict({"image": scene, "brightness": scene.mean("time")})
    computations = []

    def count(*args, **kwargs):
        computations.append(args)
        return get_sync(*args, **kwargs)

    with dask.config.set(scheduler=count):
        pixels = tree.gs.to_numpy()

    assert len(computations) == 1
    assert pixels["brightness"].shape == (2, 2, 2)


@pytest.mark.parametrize("operation", ["crop", "crop_to_grid", "reproject"])
@pytest.mark.parametrize("subtree", [False, True])
def test_spatial_transforms_keep_leaf_grids_and_group_metadata(operation, subtree):
    source = build_raster(times=2).chunk()
    root = xr.Dataset(
        coords={"time": source.time.variable, "platform": "sentinel-2"},
        attrs={"license": "CC0"},
    )
    pixels = source.drop_vars("time")
    tree = xr.DataTree.from_dict(
        {"/": root, "s2": xr.Dataset(attrs={"title": "S2"}), "s2/image": pixels}
    )
    before = tree.copy(deep=False)
    target = source.gs.geobox[:1, :1]
    selected = tree["s2"] if subtree else tree
    with dask.config.set(scheduler=_refuse):
        if operation == "crop":
            result = selected.gs.crop(target.extent, mask=False)
        else:
            result = getattr(selected.gs, operation)(target)
    leaf = result["image"] if subtree else result["s2/image"]
    raster = leaf.gs.to_dataset()
    assert raster.gs.geobox == target
    assert raster.attrs == {"license": "CC0", "title": "S2"}
    assert leaf.attrs == {}
    assert "x" not in result.coords and "spatial_ref" not in result.coords
    assert "time" in result.coords
    assert raster.platform.item() == "sentinel-2"
    xr.testing.assert_identical(result.platform, tree.platform)
    np.testing.assert_array_equal(raster.red.values, source.red.values[..., :1, :1])
    xr.testing.assert_identical(tree, before)
