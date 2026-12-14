"""Classification predicts one class for a whole temporal sample."""

import geopandas as gpd
import numpy as np
import pytest
import torch
from geopandas.testing import assert_geodataframe_equal
from torch import nn

import geosave as gs
from geosave.geodata.raster.context.typing import DayOfYear
from geosave.ml import Pipeline, PipelineData
from geosave.ml.torch import ClassificationPredictor, ModelChain
from geosave.ml.torch.typing import Image, ImageSeries
from tests.geodata.raster.sampling.conftest import DATES, build_scene

CLASS_MAP = {0: "forest", 1: "cropland"}


class Brightness(nn.Module):
    outputs = ("logits",)

    def forward(self, image: Image) -> torch.Tensor:
        score = image[:, 0].mean(dim=(-2, -1)) / 100 - 1
        return torch.stack((-score, score), dim=1)


class Season(nn.Module):
    outputs = ("logits",)

    def forward(self, image: ImageSeries, day: DayOfYear[torch.Tensor]) -> torch.Tensor:
        score = (day[:, 0] - 200).float() / 100 + image[:, 0, 0, 0, 0] / 1000
        return torch.stack((-score, score), dim=1)


def test_timeless_classification_returns_one_class_for_the_full_extent(tmp_path):
    image = build_scene(times=None).isel(x=slice(0, 8))
    pipeline = Pipeline(
        ModelChain(model=Brightness()), ClassificationPredictor(CLASS_MAP)
    )
    data = PipelineData({"image": image}, metadata={"scene": "a"})

    result = pipeline(data, device="cpu")

    assert result.metadata == data.metadata
    assert result.rasters["image"].gs.geobox == image.gs.geobox
    prediction = result.prediction
    assert isinstance(prediction, gpd.GeoDataFrame)
    assert len(prediction) == 1
    assert prediction.gs.crs == image.gs.crs
    assert prediction.gs.footprint.geom.equals(image.gs.geobox.extent.geom)
    assert prediction.gs.timespan is None
    assert prediction.class_id.item() == 0
    assert prediction.class_name.item() == CLASS_MAP[0]
    # The 10 x 8 subset has a mean red value of 48.5.
    assert prediction.confidence.item() == pytest.approx(1 / (1 + np.exp(-1.03)))

    path = prediction.gs.to_geoparquet(tmp_path / "areas.parquet")
    assert_geodataframe_equal(gs.open_vector(path), prediction)


def test_batches_preserve_dates_and_ignore_auxiliary_rasters():
    image = build_scene().isel(time=slice(0, 3))
    data = PipelineData({"image": image, "unused": build_scene().isel(x=slice(0, 2))})
    pipeline = Pipeline(
        ModelChain(model=Brightness()), ClassificationPredictor(CLASS_MAP)
    )

    prediction = pipeline(data, device="cpu", batch_size=2).prediction
    single = pipeline(data, device="cpu", batch_size=1).prediction

    assert isinstance(prediction, gpd.GeoDataFrame)
    assert isinstance(single, gpd.GeoDataFrame)
    assert_geodataframe_equal(prediction, single)
    assert prediction.class_id.tolist() == [0, 1, 1]
    assert prediction.class_name.tolist() == ["forest", "cropland", "cropland"]
    np.testing.assert_array_equal(prediction.start_datetime.values, DATES[:3])
    np.testing.assert_array_equal(prediction.end_datetime.values, DATES[:3])


def test_series_keeps_the_selected_frames_context_and_date_bounds():
    predictor = ClassificationPredictor(CLASS_MAP, gs.Sampling("MS", size=2))
    pipeline = Pipeline(ModelChain(model=Season()), predictor)

    prediction = pipeline(
        PipelineData({"image": build_scene()}), device="cpu"
    ).prediction

    assert isinstance(prediction, gpd.GeoDataFrame)
    # June-July and September-October, using the last observation of each month.
    assert prediction.class_id.values.tolist() == [0, 1]
    assert prediction.gs.timespan == (DATES[2], DATES[7])
    np.testing.assert_array_equal(prediction.start_datetime.values, DATES[[2, 5]])
    np.testing.assert_array_equal(prediction.end_datetime.values, DATES[[4, 7]])


def test_classifier_and_legend_must_have_the_same_class_count():
    predictor = ClassificationPredictor({0: "forest", 1: "cropland", 2: "water"})
    pipeline = Pipeline(ModelChain(model=Brightness()), predictor)

    with pytest.raises(ValueError, match="expected logits shaped"):
        pipeline(PipelineData({"image": build_scene(times=None)}), device="cpu")
