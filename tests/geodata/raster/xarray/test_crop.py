"""Cut out the window around a geometry."""

import dask.config
import numpy as np
import xarray as xr
from affine import Affine
from odc.geo.geobox import GeoBox
from odc.geo.geom import polygon

import geosave as gs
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


def test_crop_can_keep_only_pixels_with_their_centre_inside():
    grid = GeoBox((6, 6), Affine(10, 0, 300000, 0, -10, 60), "EPSG:32633")
    red = gs.wrap_raster(np.ones((6, 6), "float32"), grid, name="red")
    corners = [(300004, 4), (300054, 4), (300004, 54), (300004, 4)]
    triangle = polygon(corners, "EPSG:32633")

    for raster in (red, red.to_dataset().assign(cloud_cover=3.0)):
        touched = raster.gs.crop(triangle)
        inside = raster.gs.crop(triangle, all_touched=False)
        if isinstance(raster, xr.Dataset):
            touched, inside = touched.red, inside.red

        np.testing.assert_array_equal(touched.notnull(), np.tri(6, dtype=bool))
        np.testing.assert_array_equal(inside.notnull(), np.tri(6, k=-1, dtype=bool))
