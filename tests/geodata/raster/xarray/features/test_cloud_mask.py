"""Tests for Sentinel-2 cloud and validity masks."""

from __future__ import annotations

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from odc.geo.geobox import GeoBox

import geosave as gs
from tests.conftest import build_dataset
from tests.geodata.raster.xarray.features.conftest import sentinel

CHUNKS = {"time": 1, "y": 16, "x": 16}
MASKS = {
    "cdi_cloud_mask": {"b07": "B07", "b08": "B08", "b8a": "B8A"},
    "cirrus_cloud_mask": {"b10": "B10"},
    "scl_valid_mask": {"scl": "SCL"},
    "scl_cloud_mask": {"scl": "SCL"},
}


@pytest.mark.parametrize("mask", sorted(MASKS))
def test_a_mask_is_a_lazy_unnamed_bool_band_on_its_inputs_grid(mask: str) -> None:
    raster = sentinel(CHUNKS)
    before = raster.copy(deep=True)

    result = getattr(gs.features, mask)(raster=raster, **MASKS[mask])

    assert isinstance(result.data, da.Array)
    assert result.dtype == bool
    assert result.name is None
    assert result.attrs == {}
    assert result.gs.geobox == raster.gs.geobox
    xr.testing.assert_identical(
        result.coords.to_dataset(), raster.B04.coords.to_dataset()
    )
    xr.testing.assert_identical(raster, before)


def test_scl_clouds_exclude_missing_and_defective_classes():
    scene = sentinel()
    scene.SCL.values[0, 0, :8] = [0, 1, 3, 4, 8, 9, 10, 11]

    flagged = gs.features.scl_cloud_mask(scene, scl="SCL")
    np.testing.assert_array_equal(
        flagged[0, 0, :8], [False, False, True, False, True, True, True, False]
    )


def test_scl_valid_mask_keeps_only_the_classes_asked_for() -> None:
    raster = sentinel()

    assert gs.features.scl_valid_mask(raster, scl="SCL").all()
    assert not gs.features.scl_valid_mask(raster, scl="SCL", valid_classes=[5, 6]).any()


def test_s2cloudless_mask_schedules_without_running_the_model() -> None:
    raster = sentinel(CHUNKS)

    result = gs.features.s2cloudless_mask(
        raster=raster,
        b01="B01",
        b02="B02",
        b04="B04",
        b05="B05",
        b08="B08",
        b8a="B8A",
        b09="B09",
        b10="B10",
        b11="B11",
        b12="B12",
    )

    assert isinstance(result.data, da.Array)
    assert result.dtype == bool
    assert result.name is None
    assert result.gs.geobox == raster.gs.geobox


def test_cdi_agrees_for_unsigned_and_float_bands() -> None:
    raster = sentinel()[["B07", "B08", "B8A"]].astype("uint16")
    raster["B07"] = xr.ones_like(raster.B07)
    raster["B8A"] = xr.ones_like(raster.B8A)
    raster.B08.values[:] = np.random.default_rng(6).integers(0, 2, raster.B08.shape)
    expected = gs.features.cdi_cloud_mask(
        raster.astype("float32"), b07="B07", b08="B08", b8a="B8A"
    )

    eager = gs.features.cdi_cloud_mask(raster, b07="B07", b08="B08", b8a="B8A")
    lazy = gs.features.cdi_cloud_mask(
        raster.chunk(CHUNKS), b07="B07", b08="B08", b8a="B8A"
    )

    assert expected.any()
    xr.testing.assert_identical(eager, expected)
    xr.testing.assert_identical(lazy.compute(), expected)


def test_cdi_missing_pixels_have_local_chunk_independent_effects() -> None:
    grid = GeoBox.from_bbox((0, 0, 640, 640), crs="EPSG:32633", resolution=10)
    noise = np.random.default_rng(6).uniform(0.1, 0.8, (64, 64)).astype("float32")
    source = build_dataset(
        {
            "b07": (("y", "x"), np.full((64, 64), 0.3, dtype="float32")),
            "b08": (("y", "x"), noise),
            "b8a": (("y", "x"), np.full((64, 64), 0.4, dtype="float32")),
        },
        grid,
    )
    source.b07.values[10, 10] = np.nan

    eager = gs.features.cdi_cloud_mask(source, b07="b07", b08="b08", b8a="b8a")
    chunked = source.chunk({"y": 32, "x": 32})
    lazy = gs.features.cdi_cloud_mask(chunked, b07="b07", b08="b08", b8a="b8a")

    assert isinstance(lazy.data, da.Array)
    xr.testing.assert_identical(lazy.compute(), eager)
    assert not eager.values[10, 10]
    assert eager.values[50, 50]
