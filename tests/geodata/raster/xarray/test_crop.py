"""Cut out the window around a geometry."""

import dask.config
import numpy as np
import xarray as xr

from tests.geodata.conftest import _refuse, build_raster


def test_crop_keeps_the_grid_and_leaves_other_variables_unmasked():
    source = build_raster(times=2).assign(cloud_cover=("time", [12, 20])).chunk()
    column = source.gs.geobox[:, :1]

    with dask.config.set(scheduler=_refuse):
        cropped = source.gs.crop(column.extent, apply_mask=False)
        masked = source.gs.crop(column.extent)
        red = source.red.gs.crop(column.extent)

    assert cropped.gs.geobox == masked.gs.geobox == red.gs.geobox == column
    xr.testing.assert_identical(cropped.red, source.red.isel(x=slice(1)))
    xr.testing.assert_identical(masked.cloud_cover, source.cloud_cover)
    np.testing.assert_array_equal(masked.red, red)


def test_crop_masks_pixels_outside_the_geometry_with_nan():
    source = build_raster()
    corner = source.gs.geobox[:1, :1].extent
    # A triangle over the whole grid leaves one corner pixel outside.
    outline = source.gs.geobox.extent.difference(source.gs.geobox[1:, 1:].extent)

    masked = source.red.gs.crop(outline)
    window = source.red.gs.crop(outline, apply_mask=False)

    np.testing.assert_array_equal(masked, [[1000, 2000], [3000, np.nan]])
    assert window.dtype == source.red.dtype
    np.testing.assert_array_equal(window, source.red)
    assert source.red.gs.crop(corner).shape == (1, 1)
