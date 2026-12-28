"""Put rasters on another grid."""

import dask.config
import numpy as np
import pytest
import xarray as xr
from affine import Affine
from odc.geo.geobox import GeoBox

import geosave as gs
from geosave.errors import RasterValidationError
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
    wider = scene.gs.geobox.pad(1)

    # Pixels outside the raster are missing, not zero.
    expected = np.pad(scene.red.values, 1, constant_values=np.nan)
    for projected in (scene.gs.reproject(wider).red, scene.red.gs.reproject(wider)):
        assert projected.gs.geobox == wider
        np.testing.assert_array_equal(projected, expected)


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


@pytest.fixture
def mixed_scene() -> xr.Dataset:
    """Vegetation (4) beside water (6), with a measurement on the same grid."""
    grid = GeoBox((8, 8), Affine(10, 0, 300000, 0, -10, 80), "EPSG:32633")
    ids = np.tile(np.array([4, 4, 4, 4, 6, 6, 6, 6], "uint8"), (8, 1))
    legend = {4: "vegetation", 5: "bare", 6: "water"}
    scl = gs.wrap_raster(ids, grid, name="scl").gs.write_legend(legend)
    red = gs.wrap_raster(ids.astype("float32"), grid, name="red")
    return xr.Dataset({"scl": scl, "platform": ((), "S2A"), "red": red})


@pytest.fixture
def half_pixel_grid() -> GeoBox:
    return GeoBox((6, 6), Affine(10, 0, 300015, 0, -10, 65), "EPSG:32633")


def test_each_band_of_a_scene_takes_its_own_resampling(mixed_scene, half_pixel_grid):
    scene = mixed_scene.chunk()

    with dask.config.set(scheduler=_refuse):
        default = scene.gs.reproject(half_pixel_grid, resampling="bilinear")
        named = scene.gs.reproject(
            half_pixel_grid, resampling={"*": "bilinear", "scl": "mode"}
        )

    for method, projected in {"nearest": default, "mode": named}.items():
        assert list(projected.data_vars) == ["scl", "platform", "red"]
        assert projected.gs.geobox == half_pixel_grid
        assert set(np.unique(projected.red)) == {4, 5, 6}
        expected = scene.scl.gs.reproject(half_pixel_grid, resampling=method)
        xr.testing.assert_identical(projected.scl, expected)


def test_class_ids_and_quality_bits_are_never_averaged(mixed_scene, half_pixel_grid):
    classes = mixed_scene.scl
    bits = classes.drop_attrs().assign_attrs(flag_masks=[2, 4], flag_meanings="a b")
    for band in (classes, bits):
        with pytest.raises(RasterValidationError, match="class IDs"):
            band.gs.reproject(half_pixel_grid, resampling="average")

    with pytest.raises(RasterValidationError, match="class IDs"):
        mixed_scene.gs.reproject(half_pixel_grid, resampling={"scl": "average"})
    with pytest.raises(KeyError, match="SLC"):
        mixed_scene.gs.reproject(half_pixel_grid, resampling={"SLC": "mode"})

    # A mask still carries the legend of its labels.
    (classes == 6).gs.reproject(half_pixel_grid, resampling="average")


@pytest.mark.parametrize(
    "options",
    [
        {"shape": (5, 7), "always_yx": True, "num_threads": 2},
        {"resolution": "fit", "round_resolution": lambda *_: 0.0002, "tol": 0.4},
        {"tight": True},
        {"anchor": "center"},
    ],
)
def test_options_reach_odc_from_a_band_and_a_scene(mixed_scene, options):
    expected = mixed_scene.red.odc.reproject("EPSG:4326", **options).rename("red")

    band = mixed_scene.red.gs.reproject("EPSG:4326", **options)
    scene = mixed_scene.gs.reproject("EPSG:4326", resampling="nearest", **options)
    mixed = mixed_scene.gs.reproject("EPSG:4326", resampling={"scl": "mode"}, **options)

    xr.testing.assert_identical(band, expected)
    xr.testing.assert_identical(scene.red, expected)
    assert mixed.gs.geobox == mixed.scl.gs.geobox == expected.odc.geobox
