"""Segmentation classes and probabilities determine the published class IDs."""

import pytest
import xarray as xr

from geosave.geodata.raster.sampling.typing import Chipping
from geosave.ml.pipeline.prediction.torch.segmentation import SegmentationPredictor

CLASS_MAP = {0: "water", 1: "trees"}


def test_logit_bands_must_have_consecutive_class_ids_distinct_from_nodata():
    with pytest.raises(ValueError, match="class_map"):
        SegmentationPredictor({}, Chipping(2), nodata=255)
    with pytest.raises(ValueError, match="consecutive"):
        SegmentationPredictor({1: "water", 2: "trees"}, Chipping(2), nodata=255)
    with pytest.raises(ValueError, match="nodata"):
        SegmentationPredictor(CLASS_MAP, Chipping(2), nodata=0)


def test_colours_and_thresholds_must_name_classes_in_the_legend():
    with pytest.raises(ValueError, match="255.*color_map"):
        SegmentationPredictor(
            CLASS_MAP, Chipping(2), nodata=255, color_map={255: "#000000"}
        )
    with pytest.raises(ValueError, match="2.*thresholds"):
        SegmentationPredictor(CLASS_MAP, Chipping(2), nodata=255, thresholds={2: 0.8})


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), float("inf")])
def test_thresholds_must_be_probabilities(threshold):
    with pytest.raises(ValueError, match="threshold for class 1"):
        SegmentationPredictor(
            CLASS_MAP, Chipping(2), nodata=255, thresholds={1: threshold}
        )


def test_only_the_low_confidence_overlap_is_withheld():
    predictor = SegmentationPredictor(
        CLASS_MAP,
        Chipping(2, overlap=1),
        nodata=255,
        color_map={0: "#0000FF"},
        thresholds={1: 0.8},
    )
    # The middle column averages the two chips. Class 1 wins there with 0.73.
    logits = xr.DataArray(
        [[[2.0, 1.0, 0.0]], [[0.0, 2.0, 4.0]]], dims=("band", "y", "x")
    )

    class_ids = predictor.postprocess(logits).class_id

    assert class_ids.values.tolist() == [[0, 255, 1]]
    assert class_ids.gs.nodata == 255
    assert class_ids.gs.flags.class_map == CLASS_MAP
    colors = class_ids.gs.color_map
    assert colors is not None
    assert colors[0] == "#0000FF"
    assert 1 in colors
