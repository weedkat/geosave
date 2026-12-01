import pytest

from geosave.ml.pipeline.preprocessing.steps.composite import Composite
from geosave.ml.pipeline.preprocessing.steps.mask_and_scale import MaskAndScale
from tests.ml.pipeline.preprocessing.steps.conftest import build_two_collections

import xarray as xr


def test_a_leaf_step_changes_only_the_selected_leaves():
    tree = build_two_collections()

    monthly = Composite("MS", "median", nodes=["s2"])(tree)

    assert list(monthly.children) == ["s2", "s1", "dem"]
    assert monthly["s2"].time.dt.strftime("%m-%d").values.tolist() == ["07-01", "08-01"]
    xr.testing.assert_identical(monthly["s1"].to_dataset(), tree["s1"].to_dataset())


def test_a_leaf_step_refuses_a_leaf_the_tree_lacks():
    with pytest.raises(KeyError, match="'s3'"):
        MaskAndScale(nodes=["s3"])(build_two_collections())
