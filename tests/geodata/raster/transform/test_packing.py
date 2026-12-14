"""Marking pixels nodata and decoding stored values."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from dask.callbacks import Callback

from tests.conftest import place
from tests.geodata.conftest import build_raster


def test_masks_broadcast_over_time_and_keep_each_bands_storage_type():
    source = build_raster(times=2).gs.write_nodata(0)
    source["nir"] = source.nir.gs.write_nodata(65535)
    clear = xr.DataArray([[True, False], [True, True]], dims=("y", "x"))

    masked = source.gs.mask(clear)

    xr.testing.assert_identical(masked, source.gs.mask(clear.values))
    assert masked.gs.geobox == source.gs.geobox
    assert masked.red.dtype == masked.nir.dtype == np.dtype("uint16")
    assert masked.red.gs.nodata == 0
    assert masked.nir.gs.nodata == 65535
    np.testing.assert_array_equal(masked.red[:, 0], [[1000, 0], [1000, 0]])
    np.testing.assert_array_equal(masked.nir[:, 0], [[1000, 65535], [1000, 65535]])


def test_invalid_masks_and_fills_are_rejected_before_computing_pixels():
    source = build_raster().chunk()
    clear = source.red > 0
    elsewhere = clear.odc.assign_crs("EPSG:32632")
    shifted = clear.assign_coords(x=source.x + 10)

    with Callback(pretask=lambda *_: pytest.fail("mask computed pixels")):
        stored = source.gs.write_nodata(0)
        decoded = stored.gs.mask_and_scale()
        for raster in (stored, decoded, decoded.red):
            with pytest.raises(xr.AlignmentError):
                raster.gs.mask(shifted)

        with pytest.raises(ValueError, match="different CRSs"):
            source.gs.mask(elsewhere, fill=0)

        with pytest.raises(ValueError, match="not boolean"):
            source.gs.mask(source.red)

        with pytest.raises(ValueError, match="carries no fill value"):
            source.gs.mask(clear)

        with pytest.raises(ValueError, match="uint16"):
            source.gs.mask(clear, fill=2.99)


def test_changing_the_fill_preserves_existing_missing_pixels():
    raw = build_raster().red
    raw.attrs["missing_value"] = 0.0
    clear = raw != 3000

    masked = raw.gs.mask(clear)
    replaced = raw.gs.mask(clear, fill=255.0)

    assert masked.dtype == replaced.dtype == raw.dtype
    np.testing.assert_array_equal(masked, [[1000, 2000], [0, 0]])
    np.testing.assert_array_equal(replaced, [[1000, 2000], [255, 255]])
    assert replaced.gs.nodata == 255
    assert raw.gs.nodata == 0


def test_rotated_mask_requires_the_same_grid_even_when_pixel_indexes_match():
    source = build_raster().gs.write_nodata(0).chunk()
    grid = source.gs.geobox
    image = place(source, grid.rotate(15))
    mask = place(source.red > 0, grid.rotate(45))
    assert image.x.equals(mask.x) and image.y.equals(mask.y)

    with Callback(pretask=lambda *_: pytest.fail("mask computed pixels")):
        with pytest.raises(xr.AlignmentError, match="grid"):
            image.gs.mask(mask)

    xr.testing.assert_identical(image.gs.mask(image.red > 0), image)


def test_decoded_zero_survives_masking_even_when_the_stored_fill_is_zero():
    raw = build_raster().red.astype("float32")
    raw.values[:] = [[0, 2], [4, 6]]
    raw.odc.nodata = 0
    raw.attrs.update(scale_factor=np.float32(0.5), add_offset=np.float32(-1))

    decoded = raw.gs.mask_and_scale()
    masked = decoded.gs.mask(raw < 4)

    assert decoded.dtype == raw.dtype
    np.testing.assert_allclose(decoded, [[np.nan, 0], [1, 2]])
    np.testing.assert_allclose(masked, [[np.nan, 0], [np.nan, np.nan]])
    assert masked.gs.packing is None
    assert masked.encoding["_FillValue"] == 0
    xr.testing.assert_identical(masked.gs.mask_and_scale(), masked)


def test_stored_validity_is_applied_before_scaling_and_monthly_reduction():
    raw = build_raster(times=2)[["red"]]
    raw.red.values[:] = np.array([20, 105])[:, None, None]
    raw.red.attrs.update(valid_range=np.array([1, 100]), scale_factor=0.1, add_offset=5)
    raw = raw.chunk({"time": 1})

    with Callback(pretask=lambda *_: pytest.fail("decoding computed pixels")):
        decoded = raw.gs.mask_and_scale()
        band = raw.red.gs.mask_and_scale()
        monthly = decoded.gs.composite("MS", "mean")

    xr.testing.assert_identical(decoded.red, band)
    assert band.gs.packing is None
    np.testing.assert_array_equal(band.encoding["valid_range"], [1, 100])
    np.testing.assert_allclose(band[:, 0, 0], [7, np.nan])
    np.testing.assert_allclose(monthly.red, 7)
