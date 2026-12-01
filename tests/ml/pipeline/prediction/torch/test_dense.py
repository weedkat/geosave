from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr
import yaml
from torch import nn

import geosave as gs
from geosave.ml import CogPublisher, Pipeline, Preprocessor, Sentinel2L2AIngestor
from geosave.ml.torch import ModelChain, RegressionPredictor, SegmentationPredictor
from geosave.ml.torch.model.chain.spec import ModuleSpec
from geosave.ml.torch.typing import Centroid, Image

ASSETS = Path(__file__).parents[5] / "docs" / "assets"
CLASS_MAP = {0: "water", 1: "trees", 2: "crops"}


def open_samples() -> tuple[xr.DataTree, ...]:
    image = gs.open_raster(ASSETS / "training-image.tif").gs.mask_and_scale()
    return (xr.DataTree.from_dict({"image": image}),)


def build_model(classes: int) -> ModelChain:
    return ModelChain.from_config(
        {
            "encoder": {
                "name": "small_cnn",
                "init_args": {"in_channels": 4, "input_size": 64},
            },
            "decoder": {"name": "unet"},
            "head": {"name": "segmentation", "init_args": {"num_classes": classes}},
        }
    )


def test_a_class_map_covers_the_sample_grid_with_its_legend():
    samples = open_samples()
    predictor = SegmentationPredictor(
        build_model(3), class_map=CLASS_MAP, size=64, overlap=16, window="hann"
    )

    prediction = predictor(samples)

    class_map = prediction.class_id
    assert class_map.dims == ("time", "y", "x")
    assert class_map.gs.geobox == samples[0].gs.geobox
    assert class_map.dtype == np.uint8
    assert class_map.gs.nodata == 255
    assert class_map.gs.flags.classes == CLASS_MAP
    assert set(np.unique(class_map.values)) <= {0, 1, 2}


def create_logits(probabilities: list[list[float]]) -> xr.DataArray:
    """Logits whose softmax over `band` gives each pixel's probabilities, one pixel per row."""
    logits = np.log(np.array(probabilities, dtype="float32")).T
    return xr.DataArray(logits[:, np.newaxis, :], dims=("band", "y", "x"))


def test_a_class_below_its_threshold_and_an_unreached_pixel_are_nodata():
    logits = create_logits([[0.7, 0.2, 0.1], [0.1, 0.5, 0.4], [0.1, 0.8, 0.1]])
    logits[:, 0, 2] = np.nan
    predictor = SegmentationPredictor(
        build_model(3), class_map=CLASS_MAP, thresholds={1: 0.6}, size=64
    )

    class_map = predictor.postprocess(logits).class_id

    assert class_map.values.tolist() == [[0, 255, 255]]


def test_a_model_with_another_class_count_is_refused():
    predictor = SegmentationPredictor(build_model(3), class_map={0: "water"}, size=64)

    with pytest.raises(ValueError, match="3 logit bands"):
        predictor.postprocess(create_logits([[0.5, 0.3, 0.2]]))


def test_regression_names_each_band_with_its_unit():
    logits = xr.DataArray(np.ones((2, 1, 1), "float32"), dims=("band", "y", "x"))
    predictor = RegressionPredictor(
        build_model(2), variables=["biomass", "height"], units=["t/ha", "m"], size=64
    )

    quantities = predictor.postprocess(logits)

    assert list(quantities.data_vars) == ["biomass", "height"]
    assert quantities.height.attrs["units"] == "m"


class Located(nn.Module):
    """A head that predicts each class's logit as the chip's latitude."""

    returns = ("logits",)

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, image: Image, centroid: Centroid) -> Image:
        latitude = centroid[:, 0].reshape(-1, 1, 1, 1)
        return (latitude * self.scale).expand(-1, 2, *image.shape[-2:]).clone()


def test_context_inputs_are_read_from_each_chip():
    predictor = RegressionPredictor(
        ModelChain(head=ModuleSpec(Located())),
        variables=["a", "b"],
        size=128,
        context={"centroid": "centroid"},
    )

    quantities = predictor(open_samples())

    latitude = float(quantities.a.mean())
    assert 19 < latitude < 21


def test_logits_merged_in_a_staging_folder_equal_those_merged_in_memory(tmp_path):
    model = build_model(3)
    in_memory = SegmentationPredictor(model, class_map=CLASS_MAP, size=64, overlap=16)
    staged = SegmentationPredictor(
        model, class_map=CLASS_MAP, size=64, overlap=16, staging_folder=tmp_path
    )

    expected = in_memory(open_samples())
    prediction = staged(open_samples())

    xr.testing.assert_identical(prediction.compute(), expected)
    assert [path.name for path in tmp_path.iterdir()] == ["0.zarr"]


def test_a_released_pipeline_names_its_torch_classes_by_their_public_paths(tmp_path):
    pipeline = Pipeline(
        ingestors=[Sentinel2L2AIngestor("image", ["B02", "B03", "B04", "B08"])],
        preprocessor=Preprocessor([], time_freq="MS"),
        predictor=SegmentationPredictor(build_model(3), class_map=CLASS_MAP, size=64),
        publisher=CogPublisher(),
    )

    pipeline.save_pretrained(tmp_path)
    loaded = Pipeline.from_pretrained(tmp_path)

    config = yaml.safe_load((tmp_path / "pipeline.yaml").read_text())
    assert config["model"] == "geosave.ml.torch.ModelChain"
    assert config["predictor"]["class_path"] == "geosave.ml.torch.SegmentationPredictor"
    assert isinstance(loaded.predictor, SegmentationPredictor)
    assert loaded.to_config() == pipeline.to_config()
