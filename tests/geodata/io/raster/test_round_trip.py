"""Round trips and storage constraints of each raster format."""

from __future__ import annotations

import dask.config
import numpy as np
import orjson
import pytest
import xarray as xr
from odc.geo.xr import xr_coords

from geosave.errors import RasterValidationError
from geosave.geodata import io
from geosave.geodata.io.openers import open_raster, open_raster_tree
from tests.geodata.conftest import _refuse, build_dated_raster, build_raster


def build_described_raster() -> xr.Dataset:
    """Build one observation carrying every kind of metadata GeoSave states.

    Returns:
        Three packed image bands, a time cell and observation variables
        with different dimensions and dtypes.
    """
    raster = build_raster(times=1)
    raster = raster.assign(blue=raster.red)
    # Files return the names as a list.
    raster.attrs["rgb"] = ["red", "nir", "blue"]
    raster = raster.assign_attrs(title="Forest")
    raster = raster.assign_coords(
        start_datetime=("time", raster.time.values),
        end_datetime=("time", raster.time.values + np.timedelta64(1, "D")),
    )
    for name in raster.data_vars:
        raster[name].attrs.update(scale_factor=1e-4, _FillValue=np.uint16(0), units="1")
    raster.red.attrs.update(long_name="Red reflectance", wavelength="0.665")
    raster = raster.assign(
        platform=("time", ["S2A"]),
        cloud=("time", np.array([15], dtype="int16")),
        orbit=np.int32(73),
    ).assign_coords(pass_id=("time", [7]))
    return raster[["platform", "red", "cloud", "nir", "blue", "orbit"]]


def assert_same_raster(restored: xr.Dataset, written: xr.Dataset) -> None:
    """Assert two rasters state the same variables, grid, coords, attrs and pixels."""
    assert list(restored.data_vars) == list(written.data_vars)
    assert set(restored.coords) == set(written.coords)
    assert restored.gs.geobox == written.gs.geobox
    assert restored.attrs == written.attrs
    for name in written.coords:
        assert restored[name].attrs == written[name].attrs, name
        np.testing.assert_array_equal(restored[name], written[name])
    for name in written.data_vars:
        assert restored[name].attrs == written[name].attrs, name
        assert restored[name].dims == written[name].dims
        assert restored[name].dtype == written[name].dtype
        np.testing.assert_array_equal(restored[name], written[name])
    for name in written.gs.spatial_vars:
        assert restored[name].encoding["grid_mapping"] == "spatial_ref"
    for name in set(written.data_vars) - set(written.gs.spatial_vars):
        assert "grid_mapping" not in restored[name].encoding


@pytest.mark.parametrize(
    ("write", "suffix"), [(io.write_zarr, ".zarr"), (io.write_netcdf, ".nc")]
)
def test_a_store_reads_back_the_raster_written(tmp_path, write, suffix) -> None:
    written = build_described_raster()

    with open_raster(write(written, tmp_path / f"scene{suffix}")) as restored:
        assert_same_raster(restored, written)


@pytest.mark.parametrize("write", [io.write_geotiff, io.write_cog])
def test_geotiff_stores_only_spatial_variables(tmp_path, write) -> None:
    written = build_described_raster()

    path = write(written, tmp_path / "scene.tif")
    with open_raster(path) as restored:
        assert tuple(restored.data_vars) == ("red", "nir", "blue")
        assert restored.gs.geobox == written.gs.geobox
        assert restored.gs.rgb == written.gs.rgb
        assert restored.time.values == written.time.values[0]
        assert restored.gs.timespan == written.gs.timespan
        for name in restored.data_vars:
            assert restored[name].dtype == written[name].dtype
            np.testing.assert_array_equal(restored[name], written[name].isel(time=0))


def test_cog_ignores_time_axes_outside_the_spatial_variables(tmp_path):
    scene = build_raster().assign(cloud=("time", [10, 25]))
    path = scene.gs.to_cog(tmp_path / "scene.tif")
    with open_raster(path) as restored:
        assert "time" not in restored.dims
        np.testing.assert_array_equal(restored.red, scene.red)


def test_geotiff_requires_a_spatial_variable(tmp_path):
    metadata = xr.Dataset({"cloud": ("time", [10, 25])})
    with pytest.raises(RasterValidationError, match="at least one spatial variable"):
        metadata.gs.to_geotiff(tmp_path / "scene.tif")


@pytest.mark.parametrize(
    ("write", "suffix"), [(io.write_zarr_tree, ".zarr"), (io.write_netcdf_tree, ".nc")]
)
def test_tree_rejects_unknown_encoding_names_before_scheduling(tmp_path, write, suffix):
    tree = xr.DataTree.from_dict({"/optical": build_raster()})
    path = tmp_path / f"scene{suffix}"

    with pytest.raises(KeyError, match="reed"):
        write(tree, path, encoding={"reed": {"dtype": "uint8"}}, compute=False)

    assert not path.exists()


@pytest.mark.parametrize(
    ("write", "suffix"), [(io.write_zarr_tree, ".zarr"), (io.write_netcdf_tree, ".nc")]
)
def test_a_store_reads_back_the_tree_written(tmp_path, write, suffix) -> None:
    written = xr.DataTree.from_dict(
        {"/optical": build_described_raster(), "/radar": build_raster(times=1)}
    )

    with open_raster_tree(write(written, tmp_path / f"scene{suffix}")) as restored:
        assert list(restored.children) == ["optical", "radar"]
        for name in written.children:
            assert_same_raster(restored[name].to_dataset(), written[name].to_dataset())


@pytest.mark.parametrize("method,suffix", [("to_netcdf", ".nc"), ("to_zarr", ".zarr")])
def test_subtree_keeps_inherited_time_and_child_order(tmp_path, method, suffix):
    scene = build_raster(times=1).isel(time=0)
    bands = scene.drop_vars("time")
    tree = xr.DataTree.from_dict(
        {
            "/": xr.Dataset(coords={"time": scene.time.variable}),
            "/s2/red": bands[["red"]],
            "/s2/nir": bands[["nir"]],
        }
    )

    subtree = tree.children["s2"]
    destination = tmp_path / f"s2{suffix}"
    with dask.config.set(scheduler=_refuse):
        pending = getattr(subtree.gs, method)(destination, compute=False)
    assert not destination.exists()
    assert list(subtree.children) == ["red", "nir"]
    assert "time" not in subtree.to_dataset(inherit=False).coords

    path = pending.compute()
    assert path == destination
    with open_raster_tree(path) as restored:
        assert list(restored.children) == ["red", "nir"]
        for name, leaf in restored.children.items():
            raster = leaf.to_dataset(inherit="all_coords")
            xr.testing.assert_identical(raster, scene[[name]])


@pytest.mark.parametrize(
    ("write", "suffix"), [(io.write_zarr_tree, ".zarr"), (io.write_netcdf_tree, ".nc")]
)
def test_group_and_tree_match_native_cf_decoding(tmp_path, write, suffix) -> None:
    written = build_raster(times=1)
    written.x.encoding.update(scale_factor=10.0, add_offset=500005.0)
    written.red.attrs.update(
        _FillValue=np.uint16(0),
        valid_range=np.array([1000, 2000], dtype="uint16"),
        scale_factor=np.float32(0.5),
        add_offset=np.float32(-500),
    )
    tree = xr.DataTree.from_dict({"/optical": written})
    path = write(tree, tmp_path / f"scene{suffix}")

    with dask.config.set(scheduler=_refuse):
        opened = open_raster_tree(path, mask_and_scale=True)

    with (
        opened,
        open_raster(path, group="optical") as stored,
        open_raster(path, group="optical", chunks=None, mask_and_scale=True) as group,
    ):
        assert stored.red.dtype == np.dtype("uint16")
        np.testing.assert_array_equal(stored.red, written.red)
        np.testing.assert_array_equal(stored.x, [0, 1])

        assert group.gs.geobox == written.gs.geobox
        xr.testing.assert_identical(group.time, written.time)
        np.testing.assert_allclose(group.red, [[[0, 500], [1000, np.nan]]])
        np.testing.assert_array_equal(group.red.attrs["valid_range"], [1000, 2000])
        xr.testing.assert_identical(group.nir, written.nir)

        leaf = opened["optical"].to_dataset()
        assert leaf.red.chunks is not None
        xr.testing.assert_identical(leaf, group)
        xr.testing.assert_identical(stored.gs.mask_and_scale(), group)
        xr.testing.assert_identical(group.gs.mask_and_scale(), group)


@pytest.mark.parametrize(
    ("write", "suffix"), [(io.write_zarr, ".zarr"), (io.write_netcdf, ".nc")]
)
def test_dataset_rejects_unknown_encoding_names_before_scheduling(
    tmp_path, write, suffix
):
    raster = build_raster()
    path = tmp_path / f"scene{suffix}"

    with pytest.raises(KeyError, match="reed"):
        write(raster, path, encoding={"reed": {"dtype": "uint8"}}, compute=False)

    assert not path.exists()


@pytest.mark.parametrize(
    ("write", "suffix"), [(io.write_zarr, ".zarr"), (io.write_netcdf, ".nc")]
)
def test_dataset_rejects_unknown_encoding_options(tmp_path, write, suffix):
    path = tmp_path / f"scene{suffix}"

    with pytest.raises(ValueError, match="chuncks"):
        write(build_raster(), path, encoding={"red": {"chuncks": (1, 1)}})


def test_compressing_netcdf_time_bounds_preserves_the_observation_periods(tmp_path):
    import netCDF4

    raster = build_dated_raster()
    for name in raster.gs.spatial_vars:
        raster[name].gs.nodata = 65535
    path = raster.gs.to_netcdf(
        tmp_path / "scene.nc", encoding={"time_bnds": {"zlib": True}}
    )

    with netCDF4.Dataset(str(path)) as stored:
        assert stored["time_bnds"].filters()["zlib"]

    with open_raster(path) as restored:
        for name in ("start_datetime", "end_datetime"):
            np.testing.assert_array_equal(restored[name], raster[name])


def test_setting_zarr_chunks_preserves_the_array_fill_value(tmp_path):
    raster = build_dated_raster()
    for name in raster.gs.spatial_vars:
        raster[name].gs.nodata = 65535
    path = raster.gs.to_zarr(
        tmp_path / "scene.zarr", encoding={"red": {"chunks": (1, 1, 1)}}
    )

    stored = orjson.loads((path / "red" / "zarr.json").read_bytes())
    assert stored["chunk_grid"]["configuration"]["chunk_shape"] == [1, 1, 1]
    assert stored["fill_value"] == 65535


@pytest.mark.parametrize(
    ("write", "suffix"), [(io.write_zarr, ".zarr"), (io.write_netcdf, ".nc")]
)
def test_repacking_one_band_preserves_the_other_bands_encoding(
    tmp_path, write, suffix
) -> None:
    packed = build_raster()
    for name in packed.data_vars:
        packed[name].attrs.update(
            _FillValue=np.uint16(0), scale_factor=0.5, add_offset=-500.0
        )
    decoded = packed.gs.mask_and_scale()

    encoding = {"red": {"dtype": "uint8", "scale_factor": 4.0, "_FillValue": 255}}
    path = write(decoded, tmp_path / f"repacked{suffix}", encoding=encoding)

    with open_raster(path) as stored:
        assert stored.red.dtype == np.dtype("uint8")
        np.testing.assert_array_equal(stored.red, [[0, 125], [250, 255]])

        assert stored.nir.dtype == np.dtype("uint16")
        np.testing.assert_array_equal(stored.nir, packed.nir)

        xr.testing.assert_identical(stored.gs.mask_and_scale(), decoded)


@pytest.mark.parametrize(
    ("write", "suffix"), [(io.write_zarr, ".zarr"), (io.write_netcdf, ".nc")]
)
def test_float_band_can_disable_the_default_fill_value(tmp_path, write, suffix):
    scene = build_raster()[["red"]].astype("float32")
    encoding = {"red": {"_FillValue": None}}
    path = write(scene, tmp_path / f"scene{suffix}", encoding=encoding)

    with open_raster(path, mask_and_scale=False) as stored:
        assert "_FillValue" not in stored.red.attrs
        np.testing.assert_array_equal(stored.red, scene.red)


def test_single_band_geotiff_rejects_conflicting_scale_before_writing(tmp_path):
    scene = build_raster(packed=True)[["red"]]
    scene.red.encoding["scale_factor"] = 0.5
    path = tmp_path / "red.tif"

    with pytest.raises(ValueError, match="scale_factor"):
        scene.gs.to_geotiff(path)

    assert not path.exists()


def test_masked_measurements_require_a_fill_when_written_as_integers(tmp_path):
    packed = build_raster()[["red"]]
    packed.red.attrs["scale_factor"] = 0.5
    decoded = packed.gs.mask_and_scale().chunk()
    masked = decoded.where(decoded.red != 1000)
    masked.red.encoding = decoded.red.encoding

    with pytest.raises(ValueError, match="fill code"):
        masked.gs.to_netcdf(tmp_path / "missing-fill.nc")

    masked.red.encoding["_FillValue"] = np.uint16(65535)
    path = masked.gs.to_netcdf(tmp_path / "measurements.nc")

    with open_raster(path) as stored:
        np.testing.assert_array_equal(stored.red, [[1000, 65535], [3000, 0]])
        xr.testing.assert_identical(stored.gs.mask_and_scale(), masked)


@pytest.mark.parametrize(
    ("write", "suffix"),
    [("to_geotiff", ".tif"), ("to_cog", ".tif"), ("to_netcdf", ".nc")],
)
def test_failed_pixel_read_preserves_the_previous_file(tmp_path, write, suffix):
    scene = build_raster()[["red"]]
    path = getattr(scene.gs, write)(tmp_path / f"scene{suffix}")
    original = path.read_bytes()

    source = scene.chunk()
    broken = source.map_blocks(_refuse, template=source)
    pending = getattr(broken.gs, write)(path, overwrite=True, compute=False)

    with pytest.raises(AssertionError, match="pixels were computed"):
        pending.compute()

    assert path.read_bytes() == original


def test_deferred_file_write_refuses_a_new_destination_before_reading_pixels(tmp_path):
    path = tmp_path / "output" / "scene.tif"
    scene = build_raster().chunk()
    scene = scene.map_blocks(_refuse, template=scene)
    with dask.config.set(scheduler=_refuse):
        pending = scene.gs.to_cog(path.as_uri(), compute=False)

    path.parent.mkdir()
    path.write_bytes(b"another writer")
    with pytest.raises(FileExistsError):
        pending.compute(scheduler="synchronous")
    assert path.read_bytes() == b"another writer"
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("write", ["to_geotiff", "to_cog"])
def test_tiff_preserves_single_and_stacked_band_names_and_pixels(tmp_path, write):
    scene = build_raster(packed=True).chunk()
    for raster, names in [
        (scene["red"], ["red"]),
        (scene.to_dataarray("band"), list(scene.data_vars)),
    ]:
        path = tmp_path / f"{len(names)}.tif"
        pending = getattr(raster.gs, write)(path, compute=False)
        assert not path.exists()

        with open_raster(pending.compute()) as saved:
            assert list(saved.data_vars) == names
            assert saved.gs.geobox == scene.gs.geobox
            for name in names:
                np.testing.assert_array_equal(saved[name], scene[name])


@pytest.mark.parametrize("angle", [0, 30])
def test_geotiff_rejects_irregular_pixel_centers_before_writing(tmp_path, scene, angle):
    grid = scene.gs.geobox.rotate(angle)
    source = scene.red.isel(time=0).assign_coords(xr_coords(grid)).chunk()
    # The first step and the mean step agree despite a gap in the interior.
    irregular = source.isel(x=[0, 2, 3, 6])

    with (
        dask.config.set(scheduler=_refuse),
        pytest.raises(RasterValidationError, match="x"),
    ):
        irregular.gs.to_cog(tmp_path / "irregular.tif")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("field", ["dtype", "flag_values", "encoding"])
def test_cog_rejects_incompatible_bands_before_reading_pixels(tmp_path, field):
    scene = build_raster().chunk()
    if field == "dtype":
        scene["nir"] = scene.nir.astype("float32")
    elif field == "flag_values":
        scene.nir.gs.class_map = {0: "water", 1: "land"}
    else:
        scene = scene.astype("float32")
        scene.red.encoding = {
            "dtype": "uint16",
            "scale_factor": 0.1,
            "missing_value": 99,
        }
        scene.nir.encoding = {
            "dtype": "uint16",
            "scale_factor": 0.1,
            "missing_value": 98,
        }

    with (
        dask.config.set(scheduler=_refuse),
        pytest.raises(RasterValidationError, match=f"nir.*{field}"),
    ):
        scene.gs.to_cog(tmp_path / "incompatible.tif")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("dtype", "attrs", "message"),
    [
        ("bool", {}, "Unsupported GeoTIFF storage dtype"),
        ("uint16", {"_Unsigned": "false"}, "_Unsigned"),
    ],
)
def test_cog_refuses_unrepresentable_band_storage(tmp_path, dtype, attrs, message):
    band = build_raster().red.astype(dtype).assign_attrs(attrs).chunk()
    with dask.config.set(scheduler=_refuse), pytest.raises(ValueError, match=message):
        band.gs.to_cog(tmp_path / "invalid.tif")
    assert not list(tmp_path.iterdir())


def test_cog_rejects_a_legend_the_file_cannot_store(tmp_path):
    labels = build_raster().red.chunk()
    labels.gs.class_map = {0: "bg", 300: "palm"}
    labels.encoding["dtype"] = "uint8"
    with dask.config.set(scheduler=_refuse), pytest.raises(ValueError, match="uint8"):
        labels.gs.to_cog(tmp_path / "labels.tif")
    assert not list(tmp_path.iterdir())
