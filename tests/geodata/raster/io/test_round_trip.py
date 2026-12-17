"""Every raster format reads back the Dataset that was written to it."""

from __future__ import annotations

import dask.config
import numpy as np
import pytest
import xarray as xr

from geosave.geodata import io
from geosave.geodata.raster import attrs
from geosave.geodata.io.openers import open_raster, open_raster_tree
from tests.geodata.conftest import _refuse, build_raster


def build_described_raster() -> xr.Dataset:
    """Build one observation carrying every kind of metadata GeoSave states.

    Returns:
        Raster holding `red`, `nir` and `blue` over one instant, with packing,
        an RGB display, a title, a time cell, units and
        per-band attrs.
    """
    raster = build_raster(times=1).gs.write_packing(
        attrs.CFPacking(scale_factor=1e-4, fill_value=0)
    )
    raster = raster.assign(blue=raster.red)
    raster = attrs.stamp_attrs(raster, attrs.Display(rgb=["red", "nir", "blue"]))
    raster = raster.assign_attrs(title="Forest")
    raster = raster.assign_coords(
        start_datetime=("time", raster.time.values),
        end_datetime=("time", raster.time.values + np.timedelta64(1, "D")),
    )
    for name in raster.data_vars:
        raster[name].attrs["units"] = "1"
    raster.red.attrs.update(long_name="Red reflectance", wavelength="0.665")
    return raster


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
        assert restored[name].dtype == written[name].dtype
        np.testing.assert_array_equal(restored[name], written[name])


@pytest.mark.parametrize(
    ("write", "suffix"), [(io.write_zarr, ".zarr"), (io.write_netcdf, ".nc")]
)
def test_a_store_reads_back_the_raster_written(tmp_path, write, suffix) -> None:
    written = build_described_raster()

    with open_raster(write(written, tmp_path / f"scene{suffix}")) as restored:
        assert_same_raster(restored, written)


@pytest.mark.parametrize("write", ["to_geotiff", "to_cog"])
def test_a_geotiff_reads_back_the_observation_written(tmp_path, write) -> None:
    written = build_described_raster()

    restored = open_raster(getattr(written.gs, write)(tmp_path / "scene.tif"))

    # GDAL states the pixel-area convention in the file's own tags.
    assert restored.attrs.pop("AREA_OR_POINT") == "Area"
    # A GeoTIFF holds one instant, so its time dim comes back as scalar coords.
    assert_same_raster(restored, written.squeeze("time"))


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


@pytest.mark.parametrize(
    ("write", "suffix"), [(io.write_zarr_tree, ".zarr"), (io.write_netcdf_tree, ".nc")]
)
def test_group_and_tree_decode_stored_limits_before_scaling(
    tmp_path, write, suffix
) -> None:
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
        np.testing.assert_allclose(group.red, [[[0, 500], [np.nan, np.nan]]])
        xr.testing.assert_identical(group.nir, written.nir)

        leaf = opened["optical"].to_dataset()
        assert leaf.red.chunks is not None
        xr.testing.assert_identical(leaf, group)
        xr.testing.assert_identical(stored.gs.mask_and_scale(), group)
        xr.testing.assert_identical(group.gs.mask_and_scale(), group)


@pytest.mark.parametrize(
    ("write", "suffix"), [(io.write_zarr, ".zarr"), (io.write_netcdf, ".nc")]
)
def test_repacking_one_band_replaces_only_its_stored_limits(
    tmp_path, write, suffix
) -> None:
    packed = build_raster().gs.write_packing(
        attrs.CFPacking(
            fill_value=0, valid_range=[1000, 2000], scale_factor=0.5, add_offset=-500
        )
    )
    decoded = packed.gs.mask_and_scale()

    encoding = {"red": {"dtype": "uint8", "scale_factor": 2.0, "_FillValue": 255}}
    path = write(decoded, tmp_path / f"repacked{suffix}", encoding=encoding)

    with open_raster(path) as stored:
        assert stored.red.dtype == np.dtype("uint8")
        assert "valid_range" not in stored.red.attrs
        np.testing.assert_array_equal(stored.red, [[0, 250], [255, 255]])

        assert stored.nir.dtype == np.dtype("uint16")
        np.testing.assert_array_equal(stored.nir.attrs["valid_range"], [1000, 2000])
        np.testing.assert_array_equal(stored.nir, [[1000, 2000], [0, 0]])

        xr.testing.assert_identical(stored.gs.mask_and_scale(), decoded)


def test_masked_measurements_require_a_fill_when_written_as_integers(tmp_path):
    packed = build_raster()[["red"]].gs.write_packing(attrs.CFPacking(scale_factor=0.5))
    decoded = packed.gs.mask_and_scale().chunk()
    masked = decoded.gs.mask(decoded.red != 1000)

    with pytest.raises(ValueError, match="write_nodata"):
        masked.gs.to_netcdf(tmp_path / "missing-fill.nc")

    ready = masked.gs.write_nodata(65535)
    path = ready.gs.to_netcdf(tmp_path / "measurements.nc")

    with open_raster(path) as stored:
        np.testing.assert_array_equal(stored.red, [[1000, 65535], [3000, 0]])
        xr.testing.assert_identical(stored.gs.mask_and_scale(), masked)


@pytest.mark.parametrize(
    ("write", "suffix"),
    [("to_geotiff", ".tif"), ("to_cog", ".tif"), ("to_netcdf", ".nc")],
)
def test_failed_pixel_encoding_preserves_the_previous_file(tmp_path, write, suffix):
    scene = build_raster()[["red"]]
    path = getattr(scene.gs, write)(tmp_path / f"scene{suffix}")
    original = path.read_bytes()

    measurements = scene.astype("float32").chunk().where(scene.red != 1000)
    measurements.red.encoding["dtype"] = "uint16"
    pending = getattr(measurements.gs, write)(path, overwrite=True, compute=False)

    with pytest.raises(ValueError, match="write_nodata"):
        pending.compute()

    assert path.read_bytes() == original


def test_unsigned_missing_codes_are_checked_before_reinterpreting_the_sign(tmp_path):
    raw = build_raster()[["red"]].astype("int16")
    raw.red.values[:] = [[0, -3], [-2, -1]]
    raw.red.attrs.update(_Unsigned="true", _FillValue=-1, missing_value=-2)
    decoded = raw.gs.mask_and_scale()

    np.testing.assert_allclose(decoded.red, [[0, 65533], [np.nan, np.nan]])

    path = decoded.gs.to_netcdf(tmp_path / "unsigned.nc")
    with open_raster(path) as stored:
        np.testing.assert_array_equal(stored.red, [[0, -3], [-1, -1]])
        xr.testing.assert_identical(stored.gs.mask_and_scale(), decoded)


@pytest.mark.parametrize("write", ["to_geotiff", "to_cog"])
def test_tiff_preserves_single_and_stacked_band_names_and_pixels(tmp_path, write):
    scene = build_raster(packed=True).chunk()
    for raster, names in [
        (scene["red"], ["red"]),
        (scene.gs.to_array(), list(scene.data_vars)),
    ]:
        path = tmp_path / f"{len(names)}.tif"
        pending = getattr(raster.gs, write)(path, compute=False)
        assert not path.exists()

        with open_raster(pending.compute()) as saved:
            assert list(saved.data_vars) == names
            assert saved.gs.geobox == scene.gs.geobox
            for name in names:
                np.testing.assert_allclose(
                    saved[name].gs.mask_and_scale(), scene[name].gs.mask_and_scale()
                )
                np.testing.assert_array_equal(saved[name], scene[name])
