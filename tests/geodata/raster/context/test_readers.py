import numpy as np
import pytest
import xarray as xr

from geosave.geodata.raster.context.temporal import read_day_of_year
from tests.geodata.conftest import build_raster

torch = pytest.importorskip("torch")


def test_to_tensor_reads_library_and_project_readers_under_the_callers_keys():
    def read_band_count(raster: xr.Dataset) -> np.ndarray:
        return np.array(len(raster.data_vars))

    context_inputs = {"doy": read_day_of_year, "bands": read_band_count}

    _, context = build_raster(times=2).gs.to_tensor(context=context_inputs)

    assert list(context) == ["doy", "bands"]
    assert isinstance(context["doy"], torch.Tensor)
    assert context["doy"].tolist() == [152, 153]
    assert context["bands"].item() == 2
