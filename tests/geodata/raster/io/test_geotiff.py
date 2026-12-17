from __future__ import annotations

from pathlib import Path

import dask.array as da
import dask.config
import numpy as np
import pytest
import rasterio
import xarray as xr
from dask.delayed import Delayed, delayed
from rasterio.enums import ColorInterp
from rasterio.transform import from_origin
from upath import UPath

from geosave.errors import UnreadMaskWarning
from geosave.geodata.raster import attrs
from geosave.geodata.io.openers import open_raster
from geosave.geodata.raster.io import geotiff
from tests.conftest import write_cogs
from tests.geodata.conftest import (
    _refuse,
    assign_cells,
    build_raster,
)


def test_a_cog_reopens_lazily_with_its_original_bands_and_grid(tmp_path: Path):
    written = build_raster(times=0)
    path = tmp_path / "scene.tif"
    geotiff.write_cog(written, path)

    with dask.config.set(scheduler=_refuse):
        restored = geotiff.open_geotiff(path)

    with restored:
        assert list(restored.data_vars) == list(written.data_vars)
        assert restored.gs.geobox == written.gs.geobox
        for name, variable in written.data_vars.items():
            assert isinstance(restored[name].data, da.Array)
            assert restored[name].dtype == variable.dtype
            np.testing.assert_array_equal(restored[name], variable)


def test_a_band_tag_cannot_rename_a_variable_in_a_cog(tmp_path):
    source = build_raster(times=0)
    source.red.attrs["variable_name"] = "blue"
    path = tmp_path / "scene.tif"

    with pytest.raises(ValueError, match="variable_name"):
        geotiff.write_cog(source, path)

    assert not path.exists()


def test_external_band_tags_cannot_change_the_grid(tmp_path):
    path = tmp_path / "scene.tif"
    geotiff.write_geotiff(build_raster(), path)

    with rasterio.open(path, "r+") as stored:
        stored.update_tags(1, x="101")

    with pytest.raises(ValueError, match="attribute 'x'.*coordinate"):
        open_raster(path)


def test_each_band_uses_its_own_gdal_scale_offset_and_unit(tmp_path):
    path = tmp_path / "measurements.tif"
    geotiff.write_geotiff(build_raster(), path)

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


def test_an_instant_is_stated_by_the_tiff_datetime_tag(tmp_path: Path) -> None:
    instant = np.datetime64("2024-03-05T06:07:08")
    written = build_raster(times=0).assign_coords(time=instant)
    path = tmp_path / "scene.tif"
    geotiff.write_cog(written, path)

    restored = geotiff.open_geotiff(path)

    with rasterio.open(path) as src:
        assert src.tags()["TIFFTAG_DATETIME"] == "2024:03:05 06:07:08"
        # An instant covers no period.
        assert "time_coverage_start" not in src.tags()
    assert restored.time.values == instant
    # The date lives on the time coordinate alone, so dates join without conflict.
    assert "TIFFTAG_DATETIME" not in restored.attrs
    assert "start_datetime" not in restored.coords


def test_a_cog_keeps_its_time_and_the_period_it_covers(tmp_path: Path) -> None:
    passed = np.datetime64("2025-06-01T10:30:00")
    day = (np.datetime64("2025-06-01T00:00:00"), np.datetime64("2025-06-02T00:00:00"))
    written = assign_cells(build_raster(times=0).assign_coords(time=passed), [day])
    path = tmp_path / "scene.tif"
    geotiff.write_cog(written, path)

    restored = geotiff.open_geotiff(path)

    with rasterio.open(path) as src:
        assert src.tags()["TIFFTAG_DATETIME"] == "2025:06:01 10:30:00"
        assert src.tags()["time_coverage_start"] == "2025-06-01"
        assert src.tags()["time_coverage_end"] == "2025-06-02"
    assert restored.time.values == passed
    assert restored.start_datetime.values == day[0]
    assert restored.end_datetime.values == day[1]


def test_decoding_nodata_warns_when_a_separate_mask_is_unread(tmp_path):
    path = tmp_path / "masked.tif"
    source = build_raster(packed=True)[["red"]]
    geotiff.write_geotiff(source, path)

    with rasterio.open(path, "r+") as tiff:
        tiff.write_mask(np.array([[0, 255], [255, 255]], dtype="uint8"))

    with (
        pytest.warns(UnreadMaskWarning),
        open_raster(path, mask_and_scale=True) as opened,
    ):
        # The mask excludes the first pixel. Only the last has the fill value.
        np.testing.assert_allclose(opened.red, [[0.1, 0.2], [0.3, np.nan]])


def test_a_legend_colour_map_writes_a_gdal_palette(tmp_path: Path) -> None:
    labelled = build_raster()[["red"]].astype("uint8")
    written = labelled.gs.write_flags(
        {0: "bg", 1: "palm"}, {0: "#000000", 1: "#00ff00"}
    )

    path = geotiff.write_cog(written, tmp_path / "labels.tif")

    with rasterio.open(path) as src:
        assert src.colormap(1)[1] == (0, 255, 0, 255)
        # GDAL reads a palette band as palette-interpreted, whatever else it held.
        assert src.colorinterp == (ColorInterp.palette,)


def test_a_cog_uploads_to_a_remote_location(bucket: str) -> None:
    written = build_raster(times=1).isel(time=0)

    saved = geotiff.write_cog(written, f"{bucket}/scene.tif", storage_options={})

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


def test_each_raster_is_written_to_its_destination(tmp_path):
    files = {
        UPath(tmp_path / "red.tif"): build_raster()[["red"]],
        UPath(tmp_path / "nir.tif"): build_raster()[["nir"]],
    }

    written = geotiff.write_files(files)

    assert [path.name for path in written] == ["red.tif", "nir.tif"]
    assert all(path.is_file() for path in written)


def test_a_deferred_batch_waits_for_compute(tmp_path):
    files = {UPath(tmp_path / "red.tif"): build_raster()[["red"]].chunk()}

    pending = geotiff.write_files(files, compute=False)

    assert not list(tmp_path.iterdir())
    assert isinstance(pending, Delayed)
    assert [path.name for path in pending.compute()] == ["red.tif"]


def test_a_later_invalid_raster_prevents_every_write(tmp_path):
    files = {
        UPath(tmp_path / "a.tif"): build_raster(times=1),
        UPath(tmp_path / "b.tif"): build_raster(times=2),
    }

    with pytest.raises(ValueError, match="one instant"):
        geotiff.write_files(files)

    assert list(tmp_path.iterdir()) == []


def test_a_scalar_cannot_be_broadcast_into_a_geotiff_band(tmp_path):
    raster = build_raster().assign(quality=np.uint16(1))

    with pytest.raises(ValueError, match="quality.*spatial dimensions"):
        geotiff.write_geotiff(raster, tmp_path / "scene.tif")

    assert list(tmp_path.iterdir()) == []


def test_an_extra_band_axis_fails_before_the_first_file_is_written(tmp_path):
    files = {
        UPath(tmp_path / "a.tif"): build_raster(),
        UPath(tmp_path / "b.tif"): build_raster().expand_dims(level=[1, 2]),
    }

    with pytest.raises(ValueError, match="spatial dimensions"):
        geotiff.write_files(files)

    assert list(tmp_path.iterdir()) == []


def test_multiband_cog_cannot_discard_different_packing(tmp_path):
    decoded = build_raster().astype("float32").chunk()
    decoded.red.encoding.update(dtype="uint16", scale_factor=0.2, _FillValue=0)
    decoded.nir.encoding.update(dtype="uint16", scale_factor=0.3, _FillValue=0)

    with (
        dask.config.set(scheduler=_refuse),
        pytest.raises(ValueError, match="encoding"),
    ):
        geotiff.write_cog(decoded, tmp_path / "image.tif")

    assert not list(tmp_path.iterdir())


def test_nodata_only_decoding_restores_integer_geotiff_storage(tmp_path):
    raw = build_raster().gs.write_nodata(65535)
    raw.red.data = np.array([[0, 1000], [2000, 65535]], "uint16")
    decoded = raw.gs.mask_and_scale()
    path = tmp_path / "nodata.tif"

    geotiff.write_cog(decoded, path)
    with open_raster(path) as stored:
        assert stored.red.dtype == raw.red.dtype
        assert stored.red.gs.nodata == 65535
        np.testing.assert_array_equal(stored.red, raw.red)


@pytest.mark.parametrize("tiff_tags", [False, True])
def test_acdd_attrs_round_trip_with_or_without_tiff_tags(tmp_path, tiff_tags) -> None:
    import re

    source = build_raster().assign_attrs(title="Forest", license="CC-BY-4.0")
    path = tmp_path / "scene.tif"
    geotiff.write_cog(source, path, tiff_tags=tiff_tags)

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


@pytest.mark.parametrize("writer", [geotiff.write_geotiff, geotiff.write_cog])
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


@pytest.mark.parametrize("writer", [geotiff.write_geotiff, geotiff.write_cog])
def test_filesystem_opener_round_trip_without_download(writer, tmp_path, monkeypatch):
    path = UPath(f"memory://{tmp_path.name}/scene.tif")
    source = build_raster(times=0).gs.write_nodata(0)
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
            geotiff.write_geotiff(opened, rewritten)
        with open_raster(rewritten) as raw:
            for name in source.data_vars:
                np.testing.assert_array_equal(raw[name], source[name])
                assert raw[name].dtype == source[name].dtype
    finally:
        path.unlink()


@pytest.mark.parametrize("writer", [geotiff.write_geotiff, geotiff.write_cog])
def test_a_band_stack_reads_back_as_written(writer, tmp_path):
    written = build_raster(times=1).gs.write_packing(
        attrs.CFPacking(scale_factor=1e-4, fill_value=0)
    )
    written = written.assign(blue=written.red)
    written = attrs.stamp_attrs(written, attrs.Display(rgb=["red", "nir", "blue"]))
    written = written.assign_attrs(title="Forest")
    written = written.assign_coords(
        start_datetime=("time", written.time.values),
        end_datetime=("time", written.time.values + np.timedelta64(1, "D")),
    )
    for name in written.data_vars:
        written[name].attrs["units"] = "1"
    written.red.attrs.update(long_name="Red reflectance", wavelength="0.665")

    restored = open_raster(writer(written, tmp_path / "scene.tif"))

    # A GeoTIFF holds one instant, so its time dim comes back as scalar coords.
    expected = written.squeeze("time")
    assert list(restored.data_vars) == list(expected.data_vars)
    assert restored.gs.geobox == expected.gs.geobox
    assert restored.time.values == expected.time.values
    assert restored.start_datetime.values == expected.start_datetime.values
    assert restored.end_datetime.values == expected.end_datetime.values
    # GDAL adds the pixel-area convention to the file's own tags.
    assert restored.attrs.pop("AREA_OR_POINT") == "Area"
    assert restored.attrs == expected.attrs
    for name in expected.data_vars:
        assert restored[name].attrs == expected[name].attrs
        assert restored[name].dtype == expected[name].dtype
        np.testing.assert_array_equal(restored[name], expected[name])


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
