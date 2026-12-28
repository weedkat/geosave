"""Tests for projecting cloud onto the ground its shadow falls on."""

from __future__ import annotations

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from affine import Affine
from odc.geo.geobox import GeoBox

import geosave as gs
from tests.conftest import build_dataset
from tests.geodata.raster.xarray.features.conftest import sentinel

CHUNKS = {"time": 1, "y": 16, "x": 16}


def cloud(chunks: dict[str, int] | None = None) -> xr.Dataset:
    """Build a raster with a bool cloud band and sun azimuth."""
    raster = sentinel(chunks)
    return raster.assign(cloud=raster.B10 > 0.5)


@pytest.mark.parametrize("chunks", [None, CHUNKS])
def test_shadow_keeps_coordinates_grid_and_laziness(chunks) -> None:
    raster = cloud(chunks)

    result = gs.features.shadow_mask(
        raster=raster, cloud="cloud", sun_azimuth="sun_azimuth", shadow_distance_m=30
    )

    assert isinstance(result.data, da.Array) == (chunks is not None)
    assert result.dtype == bool
    assert result.name is None
    assert result.attrs == {}
    assert result.gs.geobox == raster.gs.geobox
    xr.testing.assert_identical(
        result.coords.to_dataset(), raster.cloud.coords.to_dataset()
    )


def test_shadow_is_the_same_across_chunk_edges() -> None:
    eager_mask, lazy_mask = cloud(), cloud(CHUNKS)

    eager = gs.features.shadow_mask(
        eager_mask, cloud="cloud", sun_azimuth="sun_azimuth", shadow_distance_m=30
    )
    lazy = gs.features.shadow_mask(
        lazy_mask, cloud="cloud", sun_azimuth="sun_azimuth", shadow_distance_m=30
    )

    xr.testing.assert_identical(lazy.compute(), eager)


def test_shadow_falls_opposite_the_sun_at_the_grid_resolution() -> None:
    grid = GeoBox.from_bbox((0, 0, 100, 100), crs="EPSG:32633", resolution=20)
    pixels = np.zeros((5, 5), dtype=bool)
    pixels[2, 2] = True
    mask = build_dataset({"cloud": (("y", "x"), pixels)}, grid)

    # Sun due south: shadow falls north, two 20 m pixels within 40 m.
    result = gs.features.shadow_mask(
        mask, cloud="cloud", sun_azimuth=180.0, shadow_distance_m=40
    )

    assert result.values[:, 2].tolist() == [True, True, False, False, False]
    assert result.values.sum() == 2


def test_each_date_uses_its_own_azimuth() -> None:
    mask = cloud()

    both = gs.features.shadow_mask(
        mask, cloud="cloud", sun_azimuth="sun_azimuth", shadow_distance_m=30
    )
    first = gs.features.shadow_mask(
        mask.isel(time=0), cloud="cloud", sun_azimuth=45.0, shadow_distance_m=30
    )
    second = gs.features.shadow_mask(
        mask.isel(time=1), cloud="cloud", sun_azimuth=135.0, shadow_distance_m=30
    )

    np.testing.assert_array_equal(both.isel(time=0), first)
    np.testing.assert_array_equal(both.isel(time=1), second)
    assert not np.array_equal(first, second)


def test_shadow_refuses_a_grid_that_does_not_measure_metres() -> None:
    geographic = GeoBox((4, 4), Affine(0.01, 0, 10, 0, -0.01, 20), "EPSG:4326")
    mask = build_dataset(
        {"cloud": (("y", "x"), np.ones((4, 4), dtype=bool))}, geographic
    )
    unreferenced = xr.Dataset({"cloud": (("y", "x"), np.ones((4, 4), dtype=bool))})

    with pytest.raises(ValueError, match="metres"):
        gs.features.shadow_mask(mask, cloud="cloud", sun_azimuth=180.0)
    with pytest.raises(ValueError, match="grid"):
        gs.features.shadow_mask(unreferenced, cloud="cloud", sun_azimuth=180.0)
