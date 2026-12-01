import xarray as xr

from geosave.ml.pipeline.preprocessing.steps.composite import Composite
from geosave.ml.pipeline.preprocessing.steps.mask_and_scale import MaskAndScale
from tests.ml.pipeline.preprocessing.test_preprocessor import build_raster_tree


def test_composite_passes_every_argument_to_the_dataset_method():
    decoded = MaskAndScale()(build_raster_tree())
    step = Composite("MS", "mean", closed="right", label="right", offset="1D")

    expected = (
        decoded["s2"]
        .to_dataset()
        .gs.composite("MS", "mean", closed="right", label="right", offset="1D")
    )
    xr.testing.assert_identical(step(decoded)["s2"].to_dataset(), expected)
