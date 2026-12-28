"""Band selection, decoding, display bands and storage of a scene."""

import numpy as np
import pytest
import xarray as xr
from dask.callbacks import Callback

from geosave.geodata.io.openers import open_raster
from tests.geodata.conftest import build_raster


@pytest.mark.parametrize("y,x", [("y", "x"), ("latitude", "longitude")])
def test_spatial_vars_follow_the_dataset_axes_and_variable_order(y, x):
    ds = xr.Dataset(
        {
            "cloud_cover": ("time", [12, 30]),
            "red": (("time", y, x), np.ones((2, 2, 3))),
            "time_bnds": (("time", "bounds"), [[0, 1], [1, 2]]),
            "dem": ((x, y), np.ones((3, 2))),
            "scan_angle": (x, [-5, 0, 5]),
            "mask": ((y, x), np.ones((2, 3), bool)),
        },
        coords={"time": [0, 1], "platform": ("time", ["a", "b"])},
    ).chunk()

    with Callback(pretask=lambda *_: pytest.fail("listing variables read pixels")):
        assert ds.gs.spatial_vars == ("red", "dem", "mask")
        assert ds[["time_bnds", "cloud_cover"]].gs.spatial_vars == ()


def test_decoding_moves_the_packing_to_the_encoding():
    stored = build_raster(packed=True).chunk()
    # ODC names the fill code `nodata`.
    stored.nir.attrs["nodata"] = stored.nir.attrs.pop("_FillValue")

    with Callback(pretask=lambda *_: pytest.fail("decoding read pixels")):
        scene = stored.gs.mask_and_scale()
        bands = {name: stored[name].gs.mask_and_scale() for name in ("red", "nir")}

    for name, band in bands.items():
        np.testing.assert_allclose(band, [[0.1, 0.2], [0.3, np.nan]], rtol=1e-6)
        assert band.gs.nodata is None
        assert "scale_factor" not in band.attrs
        assert band.encoding["_FillValue"] == 0
        assert band.encoding["dtype"] == np.uint16
        assert stored[name].gs.nodata == 0
        xr.testing.assert_identical(band, scene[name])


def test_decoding_to_float32_keeps_the_packing_and_integer_classes(tmp_path):
    stored = build_raster(packed=True).chunk()
    for name in ("red", "nir"):
        stored[name].attrs["scale_factor"] = 1e-4
    stored["scl"] = stored.red.astype("uint8").drop_attrs()

    with Callback(pretask=lambda *_: pytest.fail("decoding read pixels")):
        exact = stored.gs.mask_and_scale()
        scene = stored.gs.mask_and_scale(dtype="float32")
        red = stored.red.gs.mask_and_scale(dtype="float32")

    assert exact.red.dtype == np.float64
    assert scene.red.dtype == red.dtype == np.float32
    assert scene.scl.dtype == np.uint8
    assert scene.red.encoding == red.encoding == exact.red.encoding
    np.testing.assert_allclose(scene.red, exact.red, rtol=1e-6)

    scene[["red"]].to_netcdf(tmp_path / "red.nc")
    with xr.open_dataset(tmp_path / "red.nc", mask_and_scale=False) as saved:
        np.testing.assert_array_equal(saved.red, stored.red)
        assert saved.red.attrs["scale_factor"] == 1e-4


def test_decoding_changes_only_packed_values():
    stored = build_raster(packed=True)
    stored.red.attrs.update(coordinates="burned", cell_methods="time: median")
    stored["burned"] = stored.nir.drop_attrs().assign_attrs(
        units="days since 2025-01-01"
    )
    stored["code"] = (("y", "letter"), np.array([[b"a", b"b"], [b"c", b"d"]], "S1"))

    decoded = stored.gs.mask_and_scale()

    assert set(decoded.coords) == set(stored.coords)
    assert decoded.red.attrs["cell_methods"] == "time: median"
    xr.testing.assert_identical(decoded.burned, stored.burned)
    xr.testing.assert_identical(decoded.code, stored.code)


def build_bands(*common_names: str | None) -> xr.Dataset:
    """Bands whose variable names do not hint at their spectral common names."""
    pixels = xr.DataArray(np.ones((2, 2), "uint8"), dims=("y", "x"))
    raster = xr.Dataset({f"b{band}": pixels for band, _ in enumerate(common_names)})
    for band, name in enumerate(common_names):
        raster[f"b{band}"].gs.common_name = name
    return raster


def test_a_plot_without_bands_refuses_a_raster_drawing_no_colour() -> None:
    with pytest.raises(ValueError, match=r"ds\.gs\.rgb"):
        build_bands(None, "red", "green").gs.plot()


def test_rgb_tracks_the_selected_variables_independently_of_spectral_roles() -> None:
    raster = build_bands("red", "green", "blue", None)
    assert raster.gs.rgb is None

    raster.gs.rgb = ("b3", "b0", "b1")

    assert raster.gs.rgb == ("b3", "b0", "b1")
    assert raster.b2.gs.common_name == "blue"
    assert raster[["b0", "b1"]].gs.rgb is None
    assert raster.set_coords("b3").gs.rgb is None

    raster.gs.rgb = None
    assert "rgb" not in raster.attrs


def test_rgb_requires_data_variables() -> None:
    raster = build_bands(None, None).assign_coords(x=[1, 2])

    for missing in ("b2", "x"):
        with pytest.raises(KeyError, match=missing):
            raster.gs.rgb = ("b0", "b1", missing)
    assert "rgb" not in raster.attrs


@pytest.mark.parametrize(
    ("method", "suffix"), [("to_zarr", ".zarr"), ("to_netcdf", ".nc")]
)
def test_deferred_storage_waits_for_compute(tmp_path, method, suffix):
    source = build_raster().chunk({"y": 1, "x": 1})
    tasks = []
    destination = tmp_path / f"raster{suffix}"
    with Callback(pretask=lambda key, graph, state: tasks.append(key)):
        pending = getattr(source.gs, method)(destination, compute=False)
    assert tasks == []
    assert not destination.exists()

    saved = pending.compute()
    with open_raster(saved) as restored:
        xr.testing.assert_equal(restored, source)
