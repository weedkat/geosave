import dask
import pytest
import xarray as xr

from geosave.ml.pipeline.preprocessing.steps.composite import Composite
from geosave.ml.pipeline.preprocessing.steps.stack import Stack
from tests.geodata.conftest import _refuse
from tests.ml.pipeline.preprocessing.steps.conftest import build_two_collections


def test_stack_merges_the_selected_leaves_into_one_lazy_leaf_in_their_place():
    monthly = Composite("MS", "median")(build_two_collections())

    with dask.config.set(scheduler=_refuse):
        stacked = Stack("image", nodes=["s2", "s1"])(monthly)

    assert list(stacked.children) == ["image", "dem"]
    image = stacked["image"].to_dataset()
    assert list(image.data_vars) == ["red", "nir", "VV", "VH"]
    xr.testing.assert_identical(image.VV, monthly["s1"].to_dataset().VV)
    assert not stacked["image"].children


def test_stack_without_nodes_stacks_every_leaf():
    monthly = Composite("MS", "median")(build_two_collections())

    stacked = Stack("image")(monthly)

    assert list(stacked.children) == ["image"]
    assert list(stacked["image"].data_vars) == ["red", "nir", "VV", "VH", "elevation"]


def test_stack_refuses_leaves_observed_on_their_own_dates():
    with pytest.raises(ValueError, match="composite them onto the same bins"):
        Stack("image", nodes=["s2", "s1"])(build_two_collections())


def test_stack_refuses_a_name_another_leaf_holds():
    monthly = Composite("MS", "median")(build_two_collections())

    with pytest.raises(ValueError, match="'dem'"):
        Stack("dem", nodes=["s2", "s1"])(monthly)


def test_stack_needs_two_leaves():
    with pytest.raises(ValueError, match="two leaves"):
        Stack("image", nodes=["s2"])
