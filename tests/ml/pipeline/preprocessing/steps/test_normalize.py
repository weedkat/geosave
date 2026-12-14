import dask.config
import numpy as np
import pytest
import xarray as xr

from geosave.ml import Normalize
from tests.geodata.conftest import _refuse
from tests.geodata.raster.sampling.conftest import build_scene


def test_normalize_uses_per_band_statistics_in_the_requested_precision():
    source = build_scene().astype("float64") / 1000
    mean = {"red": 0.0577, "nir": 0.4}
    std = {"red": 0.0623, "nir": 0.2}

    with dask.config.set(scheduler=_refuse):
        normalized = Normalize(mean, std, targets=["s2"], dtype="float32")(
            {"s2": source}
        )["s2"]

    xr.testing.assert_identical(
        normalized.coords.to_dataset(), source.coords.to_dataset()
    )

    for name in mean:
        expected = (source[name].astype("float32") - mean[name]) / std[name]

        assert normalized[name].dtype == np.float32
        np.testing.assert_array_equal(normalized[name], expected)

    with pytest.raises(KeyError, match="nir"):
        Normalize(mean, {"red": 0.0623}, targets=["s2"])({"s2": source})
