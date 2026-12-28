from __future__ import annotations

from pathlib import Path

import dask.array as da
import dask.config
import numpy as np
import pytest
import rasterio
import xarray as xr
from affine import Affine
from dask.delayed import Delayed, delayed
from odc.geo.geobox import GeoBox
from rasterio.enums import ColorInterp
from rasterio.transform import from_origin
from upath import UPath

import geosave as gs
from geosave.errors import UnreadMaskWarning
from geosave.geodata.io.openers import open_raster
from geosave.geodata.io.raster.rasterio import (
    open_geotiff,
    write_cog,
    write_geotiff,
)
from tests.conftest import write_cogs
from tests.geodata.conftest import (
    _refuse,
    assign_cells,
    build_raster,
)


def test_a_cog_reopens_lazily_with_its_original_bands_and_grid(tmp_path: Path):
    written = build_raster(times=0)
    path = tmp_path / "scene.tif"
    write_cog(written, path)

    with dask.config.set(scheduler=_refuse):
        restored = open_geotiff(path)

    with restored:
        assert list(restored.data_vars) == list(written.data_vars)
        assert restored.gs.geobox == written.gs.geobox
        for name, variable in written.data_vars.items():
            assert isinstance(restored[name].data, da.Array)
            assert restored[name].dtype == variable.dtype
            np.testing.assert_array_equal(restored[name], variable)


def test_external_band_tags_cannot_change_the_grid(tmp_path):
    path = tmp_path / "scene.tif"
    write_geotiff(build_raster(), path)

    with rasterio.open(path, "r+") as stored:
        stored.update_tags(1, x="101")

    with pytest.raises(ValueError, match="attribute 'x'.*coordinate"):
        open_raster(path)


def test_each_band_uses_its_own_gdal_scale_offset_and_unit(tmp_path):
    path = tmp_path / "measurements.tif"
    write_geotiff(build_raster(), path)

    with rasterio.open(path, "r+") as stored:
        stored.scales = (0.01, 0.1)
        stored.offsets = (1.0, -2.0)
        stored.set_band_unit(1, "m")
        stored.set_band_unit(2, "K")

    with open_raster(path, mask_and_scale=True) as decoded:
        assert decoded.red.attrs["units"] == "m"
        assert decoded.nir.attrs["units"] == "K"
        np.testing.assert_allclose(decoded.red, [[11, 21], [31, 1]])
        np.testing.assert_allclose(decoded.nir, [[98, 198], [298, -2]])


@pytest.mark.parametrize("writer", [write_geotiff, write_cog])
def test_bands_keep_their_own_units_through_a_round_trip(writer, tmp_path):
    raster = build_raster().rename(red="height", nir="temperature")
    raster.height.attrs["units"] = "m"
    raster.temperature.attrs["units"] = "K"

    path = writer(raster, tmp_path / "measurements.tif")

    with rasterio.open(path) as stored:
        assert stored.units == ("m", "K")
    with open_geotiff(path) as restored:
        assert restored.height.attrs["units"] == "m"
        assert restored.temperature.attrs["units"] == "K"


def test_an_instant_is_stated_by_the_tiff_datetime_tag(tmp_path: Path) -> None:
    instant = np.datetime64("2024-03-05T06:07:08")
    written = build_raster(times=0).assign_coords(time=instant)
    # An observation selected from a longer series may retain old discovery tags.
    written.attrs.update(
        time_coverage_start="2024-01-01", time_coverage_end="2025-01-01"
    )
    path = tmp_path / "scene.tif"
    write_cog(written, path)

    restored = open_geotiff(path)

    with rasterio.open(path) as src:
        assert src.tags()["TIFFTAG_DATETIME"] == "2024:03:05 06:07:08"
        # An instant covers no period.
        assert "time_coverage_start" not in src.tags()
    assert restored.time.values == instant
    # The date lives on the time coordinate alone, so dates join without conflict.
    assert "TIFFTAG_DATETIME" not in restored.attrs
    assert "end_datetime" not in restored.coords


def test_a_cog_keeps_the_fractional_seconds_of_an_instant(tmp_path: Path) -> None:
    instant = np.datetime64("2019-01-01T00:20:51.024")
    path = tmp_path / "scene.tif"
    write_cog(build_raster(times=0).assign_coords(time=instant), path)

    restored = open_geotiff(path)

    assert restored.time.values == instant
    assert "end_datetime" not in restored.coords


def test_a_cog_keeps_its_time_and_the_period_it_covers(tmp_path: Path) -> None:
    passed = np.datetime64("2025-06-01T10:30:00")
    day = (np.datetime64("2025-06-01T00:00:00"), np.datetime64("2025-06-02T00:00:00"))
    written = assign_cells(build_raster(times=0).assign_coords(time=passed), [day])
    path = tmp_path / "scene.tif"
    write_cog(written, path)

    restored = open_geotiff(path)

    with rasterio.open(path) as src:
        assert src.tags()["TIFFTAG_DATETIME"] == "2025:06:01 10:30:00"
        assert src.tags()["time_coverage_start"] == "2025-06-01"
        assert src.tags()["time_coverage_end"] == "2025-06-02"
    assert restored.time.values == passed
    assert (restored.red.start_datetime, restored.red.end_datetime) == day


def test_decoding_nodata_warns_when_a_separate_mask_is_unread(tmp_path):
    path = tmp_path / "masked.tif"
    source = build_raster(packed=True)[["red"]]
    write_geotiff(source, path)

    with rasterio.open(path, "r+") as tiff:
        tiff.write_mask(np.array([[0, 255], [255, 255]], dtype="uint8"))

    with (
        pytest.warns(UnreadMaskWarning),
        open_raster(path, mask_and_scale=True) as opened,
    ):
        # The mask excludes the first pixel. Only the last has the fill value.
        np.testing.assert_allclose(opened.red, [[0.1, 0.2], [0.3, np.nan]])


def test_a_legend_colour_map_writes_a_gdal_palette(tmp_path: Path) -> None:
    written = build_raster()[["red"]].astype("uint8")
    written.red.gs.class_map = {0: "bg", 1: "palm"}
    written.red.gs.color_map = {0: "#000000", 1: "#00ff00"}

    path = write_cog(written, tmp_path / "labels.tif")

    with rasterio.open(path) as src:
        assert src.colormap(1)[1] == (0, 255, 0, 255)
        # GDAL reads a palette band as palette-interpreted, whatever else it held.
        assert src.colorinterp == (ColorInterp.palette,)


def test_a_cog_uploads_to_a_remote_location(bucket: str) -> None:
    written = build_raster(times=1).isel(time=0)

    saved = write_cog(written, f"{bucket}/scene.tif", storage_options={})

    assert saved == UPath(f"{bucket}/scene.tif")
    with rasterio.open(saved.path, opener=saved.fs.open) as src:
        assert src.descriptions == ("red", "nir")


@pytest.mark.integration
def test_cogs_round_trip_lazily(remote) -> None:
    prefix, options = remote
    source = build_raster(times=2)

    paths = write_cogs(
        source, prefix, format_paths="forest_{time:%Y%m%d}.tif", storage_options=options
    )

    assert all(str(path).startswith(prefix) for path in paths)
    for index, path in enumerate(paths):
        with dask.config.set(scheduler=_refuse):
            restored = open_raster(path, chunks={})
        np.testing.assert_array_equal(
            restored.red.values, source.red.isel(time=index).values
        )
        restored.close()


def test_a_deferred_cog_keeps_the_scheduled_bands_until_compute(tmp_path):
    scene = build_raster().chunk()
    path = UPath(tmp_path / "scene.tif")

    with dask.config.set(scheduler=_refuse):
        pending = write_cog(scene, path, compute=False)
        del scene["nir"]

    assert not list(tmp_path.iterdir())
    assert isinstance(pending, Delayed)
    assert pending.compute() == path
    with open_geotiff(path) as restored:
        assert list(restored.data_vars) == ["red", "nir"]


def test_a_cog_holds_one_observation(tmp_path):
    with pytest.raises(ValueError, match="one instant"):
        write_cog(build_raster(times=2), tmp_path / "scene.tif")

    assert not list(tmp_path.iterdir())


def test_geotiff_skips_a_scalar_without_computing_it(tmp_path):
    quality = da.from_delayed(delayed(_refuse)(), shape=(), dtype="uint16")
    raster = build_raster().assign(quality=((), quality))

    path = write_geotiff(raster, tmp_path / "scene.tif")
    with open_geotiff(path) as restored:
        assert list(restored.data_vars) == ["red", "nir"]


def test_a_band_attribute_collision_fails_before_reading_values(tmp_path):
    scene = build_raster().chunk()
    scene.nir.attrs["x"] = "reserved"
    with (
        dask.config.set(scheduler=_refuse),
        pytest.raises(ValueError, match="attribute 'x'"),
    ):
        write_cog(scene, tmp_path / "scene.tif")

    assert not list(tmp_path.iterdir())


def test_an_extra_band_axis_fails_before_writing(tmp_path):
    scene = build_raster().expand_dims(level=[1, 2])

    with pytest.raises(ValueError, match="spatial dimensions"):
        write_cog(scene, tmp_path / "scene.tif")

    assert not list(tmp_path.iterdir())


def test_multiband_cog_cannot_discard_different_packing(tmp_path):
    decoded = build_raster().astype("float32").chunk()
    decoded.red.encoding.update(dtype="uint16", scale_factor=0.2, _FillValue=0)
    decoded.nir.encoding.update(dtype="uint16", scale_factor=0.3, _FillValue=0)

    with (
        dask.config.set(scheduler=_refuse),
        pytest.raises(ValueError, match="encoding"),
    ):
        write_cog(decoded, tmp_path / "image.tif")

    assert not list(tmp_path.iterdir())


def test_nodata_only_decoding_restores_integer_geotiff_storage(tmp_path):
    raw = build_raster(nodata=65535)
    raw.red.data = np.array([[0, 1000], [2000, 65535]], "uint16")
    decoded = raw.gs.mask_and_scale()
    path = tmp_path / "nodata.tif"

    write_cog(decoded, path)
    with open_raster(path) as stored:
        assert stored.red.dtype == raw.red.dtype
        assert stored.red.gs.nodata == 65535
        np.testing.assert_array_equal(stored.red, raw.red)


@pytest.mark.parametrize("tiff_tags", [False, True])
def test_acdd_attrs_round_trip_with_or_without_tiff_tags(tmp_path, tiff_tags) -> None:
    import re

    source = build_raster().assign_attrs(title="Forest", license="CC-BY-4.0")
    path = tmp_path / "scene.tif"
    write_cog(source, path, tiff_tags=tiff_tags)

    with rasterio.open(path) as src:
        tags = src.tags()
    xml = re.search(rb"<GDALMetadata>.*?</GDALMetadata>", path.read_bytes(), re.S)
    in_gdal_xml = xml is not None and b"Forest" in xml.group(0)
    assert in_gdal_xml is not tiff_tags
    assert ("TIFFTAG_DOCUMENTNAME" in tags) is tiff_tags
    assert ("TIFFTAG_SOFTWARE" in tags) is tiff_tags
    restored = open_raster(path)
    assert restored.attrs["title"] == "Forest"
    assert restored.attrs["license"] == "CC-BY-4.0"


@pytest.mark.parametrize("writer", [write_geotiff, write_cog])
def test_writing_computes_each_source_chunk_once(writer, tmp_path):
    reads = []

    @delayed
    def block(value):
        reads.append(value)
        return np.full((32, 32), value, dtype="uint16")

    pixels = da.block(
        [
            [
                da.from_delayed(block(value), shape=(32, 32), dtype="uint16")
                for value in row
            ]
            for row in ((1, 2), (3, 4))
        ]
    )
    source = (
        xr.DataArray(
            pixels,
            dims=("y", "x"),
            coords={"y": 1000 - np.arange(64), "x": np.arange(64)},
            name="red",
        )
        .rio.write_crs("EPSG:32649")
        .to_dataset()
    )
    with dask.config.set(scheduler="synchronous"):
        path = writer(source, tmp_path / "chunks.tif")
    assert sorted(reads) == [1, 2, 3, 4]
    with rasterio.open(path) as stored:
        np.testing.assert_array_equal(stored.read(1)[::32, ::32], [[1, 2], [3, 4]])


@pytest.mark.parametrize("writer", [write_geotiff, write_cog])
def test_filesystem_opener_round_trip_without_download(writer, tmp_path, monkeypatch):
    path = UPath(f"memory://{tmp_path.name}/scene.tif")
    source = build_raster(nodata=0)
    source.red.attrs.update(scale_factor=0.01, add_offset=0.5)
    source.nir.attrs.update(scale_factor=0.01, add_offset=0.5)
    writer(source, path)
    monkeypatch.setattr(
        path.fs, "get_file", lambda *a, **kw: pytest.fail("downloaded file")
    )
    try:
        with open_raster(path, mask_and_scale=True) as opened:
            expected = xr.decode_cf(source, decode_coords=False)
            for name in source.data_vars:
                np.testing.assert_allclose(opened[name], expected[name], equal_nan=True)
            rewritten = tmp_path / "rewritten.tif"
            write_geotiff(opened, rewritten)
        with open_raster(rewritten) as raw:
            for name in source.data_vars:
                np.testing.assert_array_equal(raw[name], source[name])
                assert raw[name].dtype == source[name].dtype
    finally:
        path.unlink()


@pytest.mark.parametrize("writer", [write_geotiff, write_cog])
def test_decoded_bands_keep_their_names_and_integer_storage(writer, tmp_path):
    raster = build_raster(packed=True)
    raster.red.attrs.update(long_name="Red reflectance", units="1")
    raster.nir.attrs.update(long_name="Near infrared reflectance", units="1")
    raster.nir.values[0, 0] = 4000

    path = writer(raster.gs.mask_and_scale().chunk(), tmp_path / "scene.tif")

    with rasterio.open(path) as src:
        assert src.descriptions == ("red", "nir")
        assert all("variable_name" not in src.tags(i) for i in src.indexes)
        assert src.units == ("1", "1")
        assert src.dtypes == ("uint16", "uint16")
        assert src.scales == pytest.approx((1e-4, 1e-4))
        assert src.nodata == 0
        np.testing.assert_array_equal(src.read(), raster.to_array())


def test_lazy_chunks_follow_the_files_own_tiles(tmp_path) -> None:
    path = tmp_path / "tiled.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=1024,
        height=1024,
        count=1,
        dtype="uint16",
        crs="EPSG:32749",
        transform=from_origin(500_000.0, 9_010_240.0, 10, 10),
        tiled=True,
        blockxsize=256,
        blockysize=256,
    ) as tiff:
        tiff.write(np.zeros((1, 1024, 1024), "uint16"))

    with open_raster(path, chunks={}) as raster:
        assert raster.band_1.data.chunksize == (256, 256)


def test_a_geographic_geotiff_opens_with_the_names_of_its_grid(tmp_path):
    grid = GeoBox((4, 6), Affine(1, 0, 10, 0, -1, 48), "EPSG:4326")
    red = gs.wrap_raster(np.ones((4, 6), "float32"), grid, name="red")
    path = write_geotiff(red.to_dataset(), tmp_path / "red.tif")

    with open_raster(path, chunks={"y": 2, "x": 3}) as opened:
        assert opened.gs.geobox == grid
        xr.testing.assert_equal(opened.red, red)
