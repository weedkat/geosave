import xarray as xr

from geosave.ml.pipeline.preprocessing.steps.mask_and_scale import MaskAndScale
from tests.ml.pipeline.preprocessing.test_preprocessor import build_raster_tree


def test_mask_and_scale_runs_the_dataset_method_on_every_leaf():
    tree = build_raster_tree()

    decoded = MaskAndScale()(tree)

    expected = tree["s2"].to_dataset().gs.mask_and_scale()
    xr.testing.assert_identical(decoded["s2"].to_dataset(), expected)
