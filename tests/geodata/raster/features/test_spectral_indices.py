"""Tests for Dataset-based spectral indices."""

from __future__ import annotations

import dask.array as da
import numpy as np
import pytest
import xarray as xr

from geosave.geodata.raster import features
from tests.conftest import build_dataset
from tests.geodata.conftest import geobox

INDICES = {
    "ndvi": {"nir": "B08", "red": "B04"},
    "evi": {"nir": "B08", "red": "B04", "blue": "B02"},
    "evi2": {"nir": "B08", "red": "B04"},
    "savi": {"nir": "B08", "red": "B04"},
    "msavi2": {"nir": "B08", "red": "B04"},
    "ndre": {"nir": "B08", "red_edge": "B05"},
    "bsi": {"swir1": "B11", "red": "B04", "nir": "B08", "blue": "B02"},
    "ndbi": {"swir1": "B11", "nir": "B08"},
    "ndwi": {"green": "B03", "nir": "B08"},
    "mndwi": {"green": "B03", "swir1": "B11"},
    "ndci": {"red_edge": "B05", "red": "B04"},
    "ndmi": {"nir": "B08", "swir1": "B11"},
    "nbr": {"nir": "B08", "swir2": "B12"},
    "ndsi": {"green": "B03", "swir1": "B11"},
}


@pytest.mark.parametrize("chunked", [False, True])
def test_decoded_reflectance_is_reusable_across_indices(chunked: bool) -> None:
    raster = xr.Dataset(
        {
            "nir": (("y", "x"), np.array([[6000, 0]], dtype="uint16")),
            "red": (("y", "x"), np.array([[2000, 0]], dtype="uint16")),
        }
    )
    for name in ("nir", "red"):
        raster[name].attrs.update(scale_factor=0.0001, add_offset=0.1, _FillValue=0)
    if chunked:
        raster = raster.chunk({"y": 1, "x": 2})
    before = raster.copy(deep=True)

    stored_ndvi = features.ndvi(raster, nir="nir", red="red")
    reflectance = raster.gs.mask_and_scale()
    decoded = reflectance.copy(deep=True)

    result = reflectance.assign(
        ndvi=features.ndvi(reflectance, nir="nir", red="red"),
        evi2=features.evi2(reflectance, nir="nir", red="red"),
    )

    for band, expected in (
        (stored_ndvi, 0.4),
        (result.ndvi, 0.4),
        (result.evi2, 0.4132231405),
    ):
        assert band.dtype == np.float32
        assert band.attrs == {}
        if chunked:
            assert isinstance(band.data, da.Array)
        np.testing.assert_allclose(band.compute(), [[expected, np.nan]], atol=1e-7)
    xr.testing.assert_identical(raster, before)
    xr.testing.assert_identical(reflectance, decoded)


def test_ndvi_handles_negative_values_and_zero_denominators_on_unsigned_bands():
    raster = xr.Dataset(
        {
            "nir": (("y", "x"), np.array([[0, 0]], dtype="uint16")),
            "red": (("y", "x"), np.array([[1, 0]], dtype="uint16")),
        }
    )

    result = features.ndvi(raster, nir="nir", red="red")

    np.testing.assert_array_equal(result, [[-1, np.nan]])


@pytest.mark.parametrize(
    ("index", "want"),
    [
        ("ndvi", 0.5),
        ("evi", 0.4878048780),
        ("evi2", 0.4807692308),
        ("savi", 0.4615384615),
        ("msavi2", 0.4596875763),
        ("ndre", 0.2),
        ("bsi", 0.0),
        ("ndbi", -0.0909090909),
        ("ndwi", -0.3333333333),
        ("mndwi", -0.25),
        ("ndci", 0.3333333333),
        ("ndmi", 0.0909090909),
        ("nbr", -0.0769230769),
        ("ndsi", -0.25),
    ],
)
def test_an_index_uses_the_selected_bands(index: str, want: float) -> None:
    values = {
        "B02": 0.1,
        "B03": 0.3,
        "B04": 0.2,
        "B05": 0.4,
        "B08": 0.6,
        "B11": 0.5,
        "B12": 0.7,
    }
    raster = build_dataset(
        {
            f"selected_{name}": (("y", "x"), [[value, np.nan]])
            for name, value in values.items()
        },
        geobox(shape=(1, 2)),
    ).expand_dims(time=[np.datetime64("2025-01-01")])
    before = raster.copy(deep=True)
    selectors = {key: f"selected_{name}" for key, name in INDICES[index].items()}

    result = getattr(features, index)(raster=raster, **selectors)

    np.testing.assert_allclose(result, [[[want, np.nan]]], atol=1e-7)
    assert result.dtype == np.float32
    assert result.name is None
    assert result.attrs == {}
    assert result.gs.geobox == raster.gs.geobox
    xr.testing.assert_identical(result.coords.to_dataset(), raster.coords.to_dataset())
    xr.testing.assert_identical(raster, before)
