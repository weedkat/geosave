from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from affine import Affine
from dask.callbacks import Callback
from odc.geo.geobox import GeoBox

from geosave.geodata.raster.transform.warp import Resampling
from tests.conftest import build_dataset
from tests.conftest import build_dataset as build_raster

UTM = "EPSG:32633"
WGS84 = "EPSG:4326"


def utm_box(size: int = 256, resolution: int = 10) -> GeoBox:
    """Build a projected grid of `size` square pixels."""
    span = size * resolution
    return GeoBox.from_bbox(
        (300000, 5000000, 300000 + span, 5000000 + span), crs=UTM, resolution=resolution
    )


def scene() -> xr.Dataset:
    """Build a two-band uint16 raster on the projected grid."""
    box = utm_box()
    return build_raster(
        {
            "red": (("y", "x"), np.ones(box.shape, "uint16")),
            "nir": (("y", "x"), np.ones(box.shape, "uint16")),
        },
        box,
        nodata=0,
    )


def landcover() -> xr.Dataset:
    """Build a raster whose values are class IDs."""
    box = utm_box()
    coded = build_raster({"landcover": (("y", "x"), np.ones(box.shape, "uint8"))}, box)
    return coded.gs.write_flags({1: "water", 2: "urban"}, target=["landcover"])


def test_class_codes_cannot_be_blended_during_reprojection() -> None:
    with pytest.raises(ValueError, match="class IDs"):
        landcover().gs.reproject(WGS84, resampling="bilinear")


@pytest.mark.parametrize("resampling", ["nearest", "mode"])
def test_a_value_preserving_kernel_accepts_class_codes(
    resampling: Resampling,
) -> None:
    source = landcover().gs.write_nodata(255)
    warped = source.gs.reproject(WGS84, resampling=resampling)

    assert warped.gs.crs == WGS84
    assert set(np.unique(warped.landcover.values)) <= {1, 2, 255}


def _small(dtype: str, nodata: float | int | None) -> xr.Dataset:
    box = utm_box(size=8)
    return build_raster(
        {"red": (("y", "x"), np.full(box.shape, 5, dtype))}, box, nodata=nodata
    )


def _wider() -> GeoBox:
    """Build a grid reaching past `_small`'s, so a warp leaves uncovered pixels."""
    return GeoBox.from_bbox((300000, 5000000, 300160, 5000080), crs=UTM, resolution=10)


def test_reproject_preserves_explicit_integer_nodata() -> None:
    fill = 65535
    source = _small("uint16", fill)

    warped = source.gs.reproject(_wider())
    band = source.red.gs.reproject(_wider())

    assert warped.red.gs.nodata == fill
    assert sorted(np.unique(warped.red.values).tolist()) == sorted([5, fill])
    assert sorted(np.unique(band.values).tolist()) == sorted([5, fill])
    assert warped.red.dtype == source.red.dtype


def test_an_integer_grid_needs_a_fill_only_when_it_may_leave_gaps():
    labels = _small("uint8", None).red
    labels.values[:, :4] = 0
    labels = labels.gs.write_flags({0: "water", 5: "forest"}).chunk()

    with Callback(pretask=lambda *_: pytest.fail("reproject computed pixels")):
        smaller = labels.gs.reproject(labels.gs.geobox.zoom_out(2))
        with pytest.raises(ValueError, match="write_nodata"):
            labels.gs.reproject(_wider())
        wider = labels.gs.write_nodata(255).gs.reproject(_wider())

    assert smaller.dtype == wider.dtype == np.uint8
    np.testing.assert_array_equal(smaller[0], [0, 0, 5, 5])
    np.testing.assert_array_equal(wider[0], [0] * 4 + [5] * 4 + [255] * 8)
    assert wider.gs.nodata == 255


GRID = GeoBox((4, 4), Affine(10, 0, 300000, 0, -10, 5000000), "EPSG:32633")


def image(grid=GRID, *, dtype="uint16", fill: float = 0):
    pixels = np.arange(1, grid.shape.y * grid.shape.x + 1, dtype=dtype).reshape(
        grid.shape.yx
    )
    return build_dataset({"red": (("y", "x"), pixels)}, grid, nodata=fill)


def test_a_rotated_pixel_reprojects_only_to_its_original_cell():
    grid = GRID.rotate(30)
    source = image(grid).chunk()
    pixel = source.isel(y=slice(1, 2), x=slice(2, 3))

    with Callback(pretask=lambda *_: pytest.fail("reproject computed lazy pixels")):
        restored = pixel.gs.reproject(grid)

    expected = np.zeros(grid.shape.yx, dtype=source.red.dtype)
    expected[1, 2] = source.red.values[1, 2]

    np.testing.assert_array_equal(restored.red.values, expected)


@pytest.mark.parametrize("kernel", ["nearest", "average"])
@pytest.mark.parametrize("lazy", [False, True])
def test_cross_crs_pixels_match_explicit_rasterio_warp(kernel, lazy):
    from rasterio.enums import Resampling
    from rasterio.warp import reproject as rio_reproject

    source = image(dtype="float32", fill=-999.0)
    source.red.values[1, 1] = -999.0
    target = GRID.to_crs("EPSG:4326")
    expected = np.full(target.shape.yx, -999.0, dtype="float32")
    rio_reproject(
        source.red.values,
        expected,
        src_transform=GRID.transform,
        src_crs=str(GRID.crs),
        src_nodata=-999.0,
        dst_transform=target.transform,
        dst_crs=str(target.crs),
        dst_nodata=-999.0,
        resampling=Resampling[kernel],
    )
    if lazy:
        source = source.chunk({"x": 2, "y": 2})
    with Callback(pretask=lambda *_: pytest.fail("reproject computed lazy pixels")):
        result = source.gs.reproject(target, resampling=kernel)

    assert result.red.dims == ("latitude", "longitude")
    assert result.gs.geobox == target

    actual = result.red.compute().values
    np.testing.assert_allclose(actual, expected, rtol=1e-5)


def test_different_resampling_methods_are_explicit_operations():
    labels = image().gs.write_flags({1: "land", 2: "water"}, target=["red"])
    labels.red.values[:] = [[1, 1, 2, 2]] * 4
    height = image(dtype="float32").rename(red="height")
    target = GRID.zoom_out(2)

    with Callback(pretask=lambda *_: pytest.fail("reprojection computed lazy pixels")):
        result = xr.merge(
            [
                labels.chunk().gs.reproject(target, resampling="mode"),
                height.chunk().gs.reproject(target, resampling="average"),
            ],
            join="exact",
        )

    np.testing.assert_array_equal(result.red.values, [[1, 2], [1, 2]])
    np.testing.assert_array_equal(result.height.values, [[3.5, 5.5], [11.5, 13.5]])


def test_dataset_reproject_preserves_each_bands_nodata_and_values():
    source = image()
    source["nir"] = source.red.astype("float32").gs.write_nodata(-999)
    source = source.chunk()
    original = source.copy(deep=False)
    target = GeoBox((4, 8), GRID.affine, GRID.crs)

    with Callback(pretask=lambda *_: pytest.fail("reproject computed pixels")):
        result = source.gs.reproject(target)

    xr.testing.assert_identical(source, original)
    assert result.red.gs.nodata == 0
    assert result.nir.gs.nodata == -999
    np.testing.assert_array_equal(result.red[:, :4], source.red)
    np.testing.assert_array_equal(result.nir[:, :4], source.nir)
    assert (result.red[:, 4:] == 0).all().compute().item()
    assert (result.nir[:, 4:] == -999).all().compute().item()


def test_resampling_excludes_missing_codes_and_out_of_range_pixels():
    source = image().red
    source.values[:] = np.tile([[0, 100], [100, 150]], (2, 2))
    source.attrs.pop("_FillValue")
    source.attrs.update(missing_value=0, valid_max=100, add_offset=-100)
    target = GRID.zoom_out(2)

    stored = source.gs.reproject(target, resampling="average")
    decoded = source.gs.mask_and_scale().gs.reproject(target, resampling="average")

    np.testing.assert_array_equal(stored, 100)
    assert stored.gs.nodata == 0
    np.testing.assert_allclose(decoded, 0)
    assert decoded.gs.packing is None
    assert decoded.encoding["missing_value"] == 0


@pytest.mark.parametrize("lazy", [False, True])
def test_average_excludes_both_nan_and_the_stored_fill(lazy):
    source = image(dtype="float32", fill=-9999).red
    source.values[:] = np.tile([[np.nan, -9999], [10, 20]], (2, 2))
    source.values[:2, 2:] = np.nan
    source.values[2:, :2] = 0
    if lazy:
        source = source.chunk({"x": 2, "y": 2})

    target = GRID.zoom_out(2)
    with Callback(pretask=lambda *_: pytest.fail("resampling computed pixels")):
        stored = source.gs.reproject(target, resampling="average")
        decoded = source.gs.mask_and_scale().gs.reproject(target, resampling="average")

    assert stored.dtype == source.dtype
    assert stored.gs.nodata == -9999
    np.testing.assert_array_equal(stored, [[15, -9999], [0, 15]])
    np.testing.assert_allclose(stored.gs.mask_and_scale(), decoded)
