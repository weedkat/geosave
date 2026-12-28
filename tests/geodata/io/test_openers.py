"""Public readers select a format, subset the data and preserve raster metadata."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
import zarr
from upath import UPath

from geosave import io, open_raster, open_raster_tree, open_vector
from geosave.geodata.io.raster import netcdf
from geosave.geodata.io.raster import zarr as zarr_io
from geosave.geodata.io.raster.rasterio import write_cog
from tests.geodata.conftest import build_raster


def _flat():
    return build_raster(times=1).squeeze("time", drop=False)


@pytest.mark.parametrize("suffix", [".zarr", ".nc"])
@pytest.mark.parametrize("grouped", [False, True])
def test_dataset_and_tree_openers_preserve_the_requested_shape_without_computing_pixels(
    tmp_path, suffix, grouped
):
    import dask.array as da
    import dask.config

    source = build_raster(times=2)
    written = xr.DataTree.from_dict({"/scene": source}) if grouped else source
    path = tmp_path / f"scene{suffix}"
    if suffix == ".zarr":
        written.gs.to_zarr(path)
    else:
        written.gs.to_netcdf(path)

    def refuse(*args, **kwargs):
        raise AssertionError("Opening computed pixels")

    with dask.config.set(scheduler=refuse):
        restored = open_raster(path, group="scene" if grouped else None)
    with restored:
        assert isinstance(restored, xr.Dataset)
        assert isinstance(restored.red.data, da.Array)
        xr.testing.assert_equal(restored, source)

    with dask.config.set(scheduler=refuse):
        tree = open_raster_tree(path)
    with tree:
        assert isinstance(tree, xr.DataTree)
        assert tree.groups == (("/", "/scene") if grouped else ("/",))
        dataset = tree["scene"].to_dataset() if grouped else tree.to_dataset()
        assert isinstance(dataset.red.data, da.Array)
        xr.testing.assert_equal(dataset, source)

    with open_raster(path) as root:
        assert isinstance(root, xr.Dataset)
        if grouped:
            assert not root.data_vars
        else:
            xr.testing.assert_equal(root, source)


@pytest.mark.parametrize(
    ("suffix", "open_dataset", "open_tree"),
    [
        (".zarr", io.open_zarr, io.open_zarr_tree),
        (".nc", io.open_netcdf, io.open_netcdf_tree),
    ],
)
@pytest.mark.parametrize("remote", [False, True])
def test_format_openers_read_one_group_or_the_whole_tree(
    tmp_path, bucket, suffix, open_dataset, open_tree, remote
):
    from tests.geodata.io.raster.test_round_trip import (
        assert_same_raster,
        build_described_raster,
    )

    source = build_described_raster()
    tree = xr.DataTree.from_dict({"/nested/scene": source})
    destination = f"{bucket}/tree{suffix}" if remote else tmp_path / f"tree{suffix}"
    writer = tree.gs.to_zarr if suffix == ".zarr" else tree.gs.to_netcdf
    path = writer(destination)

    with open_dataset(path, group="nested/scene", chunks={}) as restored:
        assert isinstance(restored, xr.Dataset)
        assert restored.red.chunks is not None
        assert_same_raster(restored, source)

    with open_tree(path, chunks={}) as restored:
        assert isinstance(restored, xr.DataTree)
        assert restored.groups == ("/", "/nested", "/nested/scene")
        assert_same_raster(restored["nested/scene"].to_dataset(), source)


def test_group_selection_is_not_supported_for_banded_files():
    with pytest.raises(ValueError, match="group is only supported"):
        open_raster("scene.tif", group="scene")


def test_tree_opening_requires_a_hierarchical_format():
    with pytest.raises(ValueError, match="requires Zarr or NetCDF"):
        open_raster_tree("scene.tif")


@pytest.mark.parametrize("suffix", [".geojson", ".gpkg", ".parquet"])
def test_vector_column_selection_retains_geometry_and_filters_bbox(tmp_path, suffix):
    import geopandas as gpd
    from shapely.geometry import Point

    features = gpd.GeoDataFrame(
        {"class": [1, 2], "other": [3, 4]},
        geometry=[Point(0, 0), Point(10, 10)],
        crs=4326,
    )
    writer = {
        ".geojson": features.gs.to_geojson,
        ".gpkg": features.gs.to_geopackage,
        ".parquet": features.gs.to_geoparquet,
    }[suffix]
    kwargs = {"write_covering_bbox": True} if suffix == ".parquet" else {}
    saved = writer(tmp_path / f"features{suffix}", **kwargs)
    result = open_vector(saved, columns=["class"], bbox=(-1, -1, 1, 1))

    assert result["class"].tolist() == [1]
    assert "other" not in result
    assert result.geometry.tolist() == [Point(0, 0)]
    assert result.crs == features.crs


def test_remote_vector_reads_accept_storage_options(tmp_path, bucket):
    import geopandas as gpd
    from shapely.geometry import Point

    plots = gpd.GeoDataFrame({"class": [2]}, geometry=[Point(1, 3)], crs=4326)
    local = plots.gs.to_geoparquet(tmp_path / "plots.parquet")
    remote = UPath(f"{bucket}/plots.parquet")
    remote.write_bytes(local.read_bytes())

    restored = open_vector(str(remote), storage_options={"skip_instance_cache": True})

    assert restored.geometry.tolist() == plots.geometry.tolist()
    assert restored["class"].tolist() == [2]


def test_remote_raster_opens_lazily_with_query_parameters(tmp_path, bucket):
    from rasterio.errors import RasterioIOError

    source = _flat()
    local = tmp_path / "scene.tif"
    write_cog(source, local)
    url = f"{bucket}/scene.tif?st=2026-10-11&sig=CXPh%3D"
    UPath(url).write_bytes(local.read_bytes())

    with open_raster(url) as restored:
        assert restored.red.chunks is not None
        np.testing.assert_array_equal(restored.red.compute(), source.red)

    with pytest.raises(RasterioIOError):
        open_raster(f"{bucket}/missing.tif")


# A GeoTIFF holds one band stack with one packing; per-variable packing is
# netCDF's and Zarr's.
@pytest.mark.parametrize(
    ("suffix", "writer"),
    [
        ("nc", netcdf.write_netcdf),
        ("zarr", zarr_io.write_zarr),
    ],
)
@pytest.mark.parametrize("decoded", [False, True])
def test_both_representations_round_trip_per_variable_packing(
    tmp_path, suffix, writer, decoded
):
    source = build_raster()
    source.red.attrs.update(
        _FillValue=np.uint16(65535), scale_factor=0.0001, add_offset=-0.1
    )
    source.nir.attrs.update(
        _FillValue=np.uint16(65535), scale_factor=0.0002, add_offset=-0.2
    )
    for name in source.data_vars:
        source[name].data = np.array([[0, 2000], [3000, 65535]], "uint16")
    expected = source.gs.mask_and_scale()
    written = expected if decoded else source
    path = tmp_path / f"scene.{suffix}"

    writer(written.chunk({"x": 1, "y": 1}), path)

    with open_raster(path, mask_and_scale=False) as restored:
        assert restored.gs.geobox == source.gs.geobox
        for name in source.data_vars:
            assert restored[name].dtype == source[name].dtype
            np.testing.assert_array_equal(restored[name], source[name])
            assert "scale_factor" not in restored[name].encoding
            assert (
                restored[name].attrs["scale_factor"]
                == source[name].attrs["scale_factor"]
            )
            assert restored[name].attrs["_FillValue"] == 65535

    with open_raster(path, mask_and_scale=True) as restored:
        for name in source.data_vars:
            np.testing.assert_allclose(
                restored[name], expected[name], atol=1e-7, equal_nan=True
            )
            assert "scale_factor" not in restored[name].attrs
            assert (
                restored[name].encoding["scale_factor"]
                == source[name].attrs["scale_factor"]
            )
            assert restored[name].encoding["_FillValue"] == 65535

    # Rewriting an externally decoded read must also encode exactly once.
    rewritten = tmp_path / f"rewritten.{suffix}"
    with open_raster(path, mask_and_scale=True) as loaded:
        writer(loaded, rewritten)
    with open_raster(rewritten, mask_and_scale=False) as restored:
        np.testing.assert_array_equal(restored.red, source.red)

    if suffix == "zarr":
        stored = zarr.open_group(path)["red"]
        assert isinstance(stored, zarr.Array)
        assert stored.fill_value == 65535


def test_a_csv_and_a_parquet_table_open_as_the_same_dataframe(tmp_path):
    import pandas as pd

    import geosave as gs

    rows = pd.DataFrame({"image": ["a.tif", "b.tif"], "split": ["train", "val"]})
    rows.to_csv(tmp_path / "tiles.csv", index=False)
    rows.to_parquet(tmp_path / "tiles.parquet")

    pd.testing.assert_frame_equal(io.open_csv(tmp_path / "tiles.csv"), rows)
    pd.testing.assert_frame_equal(io.open_parquet(tmp_path / "tiles.parquet"), rows)
    pd.testing.assert_frame_equal(gs.open_table(tmp_path / "tiles.csv"), rows)
    pd.testing.assert_frame_equal(gs.open_table(tmp_path / "tiles.parquet"), rows)


@pytest.mark.parametrize(("suffix", "driver"), [(".png", "PNG"), (".jpg", "JPEG")])
def test_a_picture_opens_on_a_pixel_grid_without_a_crs(tmp_path, suffix, driver):
    import rasterio
    from rasterio.errors import NotGeoreferencedWarning

    path = tmp_path / f"picture{suffix}"
    with rasterio.open(
        path, "w", driver=driver, width=5, height=4, count=3, dtype="uint8"
    ) as picture:
        picture.write(np.zeros((3, 4, 5), dtype="uint8"))

    with pytest.warns(NotGeoreferencedWarning):
        image = open_raster(path)

    assert image.gs.crs is None
    assert image.gs.geobox is not None
    assert image.gs.geobox.shape == (4, 5)
    assert len(image.data_vars) == 3
