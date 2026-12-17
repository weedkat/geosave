import dask.array as da
import numpy as np
import pytest
from odc.geo.xr import wrap_xr

from geosave import attrs
from tests.geodata.conftest import geobox


def build_label(values: np.ndarray, *, chunks: int | None = None):
    label = wrap_xr(values, geobox(shape=values.shape)).rename("label")
    if chunks is not None:
        label = label.chunk(chunks)

    label = label.gs.write_packing(attrs.CFPacking(fill_value=0, valid_range=[1, 3]))
    label = label.gs.write_flags({0: "unlabelled", 1: "water", 2: "trees", 3: "grass"})

    return label


def test_remap_flags_merges_classes_and_moves_nodata_lazily():
    label = build_label(np.array([[0, 1], [2, 3]], dtype="uint8"), chunks=1)

    remapped = label.gs.remap_flags({1: 0, 2: 1, 3: 1}, nodata=255)

    assert isinstance(remapped.data, da.Array)
    assert remapped.gs.geobox == label.gs.geobox
    np.testing.assert_array_equal(remapped.values, [[255, 0], [1, 1]])
    assert remapped.gs.nodata == 255
    assert remapped.gs.flags is None

    decoded = remapped.gs.mask_and_scale()

    np.testing.assert_array_equal(decoded.values, [[np.nan, 0], [1, 1]])


def test_remap_flags_refuses_a_value_the_mapping_does_not_list():
    label = build_label(np.array([[0, 1], [2, 3]], dtype="uint8"))

    with pytest.raises(ValueError, match=r"flag values \[3\]"):
        label.gs.remap_flags({1: 0, 2: 1}, nodata=255).compute()


def test_dataset_remaps_only_the_selected_bands():
    label = build_label(np.array([[0, 1], [2, 3]], dtype="uint8"), chunks=1)
    targets = label.to_dataset().assign(other=label)
    mapping = {1: 0, 2: 1, 3: 1}

    selected = targets.gs.remap_flags(mapping, nodata=255, target=["label"])

    assert isinstance(selected.label.data, da.Array)
    assert selected.label.identical(label.gs.remap_flags(mapping, nodata=255))
    assert selected.other.identical(targets.other)

    both = targets.gs.remap_flags(mapping, nodata=255)
    assert both.label.identical(selected.label)
    assert both.other.identical(selected.label.rename("other"))
