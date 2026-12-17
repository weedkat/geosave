import numpy as np
import pytest
import xarray as xr

import geosave as gs
from tests.geodata.conftest import build_raster


def test_default_context_returns_numpy_arrays():
    context = gs.read_context(build_raster(), {"centre": gs.context.read_centroid})
    assert isinstance(context["centre"], np.ndarray)
    assert context["centre"].shape == (2,)


def test_read_context_uses_library_and_project_readers_under_the_callers_keys():
    def read_band_count(raster: xr.Dataset) -> np.ndarray:
        return np.array(len(raster.data_vars))

    torch = pytest.importorskip("torch")
    context_inputs = {"doy": gs.context.read_day_of_year, "bands": read_band_count}

    context = gs.read_context(build_raster(times=2), context_inputs, output="tensor")

    assert list(context) == ["doy", "bands"]
    assert isinstance(context["doy"], torch.Tensor)
    assert context["doy"].tolist() == [152, 153]
    assert context["bands"].item() == 2
