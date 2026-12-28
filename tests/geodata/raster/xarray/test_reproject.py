"""Put rasters on another grid."""

import dask.config
import numpy as np
import pytest
import xarray as xr

from tests.geodata.conftest import _refuse, build_raster


def test_dataset_and_single_band_use_the_same_destination_grid():
    scene = build_raster(times=2, packed=True).assign_attrs(title="Forest")
    scene.red.gs.long_name = "Red reflectance"

    projected = scene.gs.reproject("EPSG:4326", resolution=0.0001)

    assert projected.gs.crs.epsg == 4326
    assert projected.gs.geobox.resolution.x == pytest.approx(0.0001)
    assert projected.gs.title == "Forest"
    assert list(projected.data_vars) == ["red", "nir"]
    assert projected.red.dims == ("time", "latitude", "longitude")
    assert projected.red.gs.long_name == "Red reflectance"
    assert projected.red.gs.nodata == 0
    assert projected.time.variable.identical(scene.time.variable)
    red = scene.red.gs.reproject("EPSG:4326", resolution=0.0001)
    xr.testing.assert_identical(projected.red, red)


def test_the_code_for_saving_does_not_mask_decoded_measurements():
    scene = build_raster(packed=True).chunk().gs.mask_and_scale()
    # Zero is the stored fill code, and here also a valid measurement.
    scene["red"] = scene.red.copy(data=np.array([[0, 2], [3, np.nan]], "float32"))
    assert scene.red.encoding["_FillValue"] == 0
    grid = scene.gs.geobox.zoom_out(0.5)

    projected = scene.chunk().gs.reproject(grid)

    assert projected.gs.geobox == grid
    assert projected.red.chunks is not None
    expected = scene.red.values.repeat(2, axis=0).repeat(2, axis=1)
    np.testing.assert_array_equal(projected.red, expected)


def test_reprojection_keeps_nonspatial_variables_and_their_coordinates():
    source = (
        build_raster(times=2, nodata=0)
        .assign(
            platform=("time", ["S2A", "S2B"]),
            time_bnds=(("time", "bounds"), [[0, 1], [1, 2]]),
        )
        .assign_coords(bounds=["start", "end"])
        .chunk()
    )

    with dask.config.set(scheduler=_refuse):
        projected = source.gs.reproject(source.gs.geobox.zoom_out(0.5), dtype="float32")

    assert projected.red.shape == (2, 4, 4)
    for name in ("platform", "time_bnds", "bounds"):
        assert projected[name].variable.identical(source[name].variable)


def test_average_excludes_missing_measurements():
    scene = build_raster(packed=True).chunk().gs.mask_and_scale()
    grid = scene.gs.geobox.zoom_out(2)

    with dask.config.set(scheduler=_refuse):
        projected = scene.red.gs.reproject(grid, resampling="average")

    assert projected.name == "red"
    assert projected.dtype == np.float32
    assert projected.compute().item() == pytest.approx(0.2)
