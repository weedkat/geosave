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
    stored = build_raster(packed=True)
    # ODC names the fill code `nodata`.
    stored.nir.attrs["nodata"] = stored.nir.attrs.pop("_FillValue")

    decoded = stored.gs.mask_and_scale()

    for name in ("red", "nir"):
        band = decoded[name]
        assert band.dtype == np.float32
        np.testing.assert_allclose(band, [[0.1, 0.2], [0.3, np.nan]], rtol=1e-6)
        assert band.gs.nodata is None
        assert "scale_factor" not in band.attrs
        assert band.encoding["_FillValue"] == 0
        assert band.encoding["scale_factor"] == np.float32(1e-4)
        assert band.encoding["dtype"] == np.uint16
        assert stored[name].gs.nodata == 0


def test_decoding_reads_unsigned_and_missing_values_as_xarray_does():
    scene = build_raster().astype("int16")
    for band in scene.data_vars.values():
        band.attrs.update(missing_value=0, _Unsigned="true")

    xr.testing.assert_identical(
        scene.gs.mask_and_scale(), xr.decode_cf(scene, decode_times=False)
    )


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
