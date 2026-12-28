import dask.config
import numpy as np
import pytest
import xarray as xr

from geosave.ml import Normalize, SelectBands
from tests.geodata.conftest import _refuse
from tests.geodata.raster.scene import build_scene


def test_normalize_uses_per_band_statistics_in_the_requested_precision():
    source = build_scene().astype("float64") / 1000
    mean = [0.4, 0.0577]
    std = [0.2, 0.0623]

    with dask.config.set(scheduler=_refuse):
        selected = SelectBands(bands=["nir", "red"], targets=["s2"])({"s2": source})
        normalized = Normalize(mean=mean, std=std, targets=["s2"], dtype="float32")(
            selected
        )["s2"]

    xr.testing.assert_identical(
        normalized.coords.to_dataset(), source.coords.to_dataset()
    )

    for i, name in enumerate(["nir", "red"]):
        expected = (source[name].astype("float32") - mean[i]) / std[i]

        assert normalized[name].dtype == np.float32
        np.testing.assert_array_equal(normalized[name], expected)


@pytest.mark.parametrize(
    "mean,std", [([0.4], [0.2, 0.1]), ([0.4, 0.1], [0.2, 0.1, 0.3])]
)
def test_normalize_requires_one_statistic_per_selected_band(mean, std):
    with pytest.raises(ValueError, match="one value per band"):
        Normalize(mean=mean, std=std, targets=["s2"])({"s2": build_scene()})
