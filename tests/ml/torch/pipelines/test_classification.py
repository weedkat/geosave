"""Classification predicts one class for a whole temporal group."""

import geopandas as gpd
import numpy as np
import pytest
import torch
from geopandas.testing import assert_geodataframe_equal
from tensordict import TensorDictBase
from tensordict.nn import dispatch
from torch import nn

import geosave as gs
from geosave.geodata.raster.context.temporal import read_day_of_year
from geosave.ml import (
    ClassificationOutput,
    RasterPreprocessor,
)
from geosave.ml.torch import (
    ClassificationPipeline,
    Model,
    Module,
)
from tests.geodata.raster.sampling.conftest import DATES, build_scene

CLASS_MAP = {0: "forest", 1: "cropland"}


class Brightness(Module):
    in_keys = ["image"]
    out_keys = ["logits"]

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        image = tensordict[self.in_keys[0]]
        score = image[:, 0].mean(dim=(-2, -1)) / 100 - 1
        tensordict[self.out_keys[0]] = torch.stack((-score, score), dim=1)
        return tensordict


class Season(Module):
    in_keys = ["image", "day_of_year"]
    out_keys = ["logits"]
    context = {
        "day_of_year": read_day_of_year,
    }

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        image = tensordict[self.in_keys[0]]
        day = tensordict[self.in_keys[1]]
        score = (day[:, 0] - 200).float() / 100 + image[:, 0, 0, 0, 0] / 1000
        tensordict[self.out_keys[0]] = torch.stack((-score, score), dim=1)
        return tensordict


def test_timeless_classification_returns_one_class_for_the_full_extent(tmp_path):
    image = build_scene(times=None).isel(x=slice(0, 8))
    pipeline = ClassificationPipeline(
        Model({"model": Brightness()}),
        class_map=CLASS_MAP,
    )

    result = pipeline(rasters={"image": image}, device="cpu")

    prediction = result.classifications
    assert isinstance(prediction, gpd.GeoDataFrame)
    assert len(prediction) == 1
    assert prediction.gs.crs == image.gs.crs
    assert prediction.gs.footprint.geom.equals(image.gs.geobox.extent.geom)
    assert prediction.gs.timespan is None
    assert prediction.class_id.item() == 0
    assert prediction.class_name.item() == CLASS_MAP[0]
    # The 10 x 8 subset has a mean red value of 48.5.
    assert prediction.confidence.item() == pytest.approx(1 / (1 + np.exp(-1.03)))

    path = result.publish(tmp_path / "areas.parquet")
    assert_geodataframe_equal(gs.open_vector(path), prediction)


def test_batches_preserve_dates_and_ignore_auxiliary_rasters():
    image = build_scene().isel(time=slice(0, 3))
    data = {"image": image, "unused": build_scene().isel(x=slice(0, 2))}
    pipeline = ClassificationPipeline(
        Model({"model": Brightness()}),
        class_map=CLASS_MAP,
        preprocessor=RasterPreprocessor([], outputs=["image"]),
    )

    output = pipeline(rasters=data, device="cpu", batch_size=2)
    assert isinstance(output, ClassificationOutput)
    prediction = output.classifications
    single = pipeline(rasters=data, device="cpu", batch_size=1).classifications

    assert isinstance(prediction, gpd.GeoDataFrame)
    assert isinstance(single, gpd.GeoDataFrame)
    assert_geodataframe_equal(prediction, single)
    assert prediction.class_id.tolist() == [0, 1, 1]
    assert prediction.class_name.tolist() == ["forest", "cropland", "cropland"]
    np.testing.assert_array_equal(prediction.start_datetime.values, DATES[:3])
    np.testing.assert_array_equal(prediction.end_datetime.values, DATES[:3])


def test_series_keeps_the_selected_frames_context_and_date_bounds():
    pipeline = ClassificationPipeline(
        Model({"model": Season()}),
        class_map=CLASS_MAP,
        temporal_freq="MS",
        temporal_size=2,
    )

    prediction = pipeline(
        rasters={"image": build_scene()}, device="cpu"
    ).classifications

    assert isinstance(prediction, gpd.GeoDataFrame)
    # June-July and September-October, using the last observation of each month.
    assert prediction.class_id.values.tolist() == [0, 1]
    assert prediction.gs.timespan == (DATES[2], DATES[7])
    np.testing.assert_array_equal(prediction.start_datetime.values, DATES[[2, 5]])
    np.testing.assert_array_equal(prediction.end_datetime.values, DATES[[4, 7]])


def test_classifier_and_legend_must_have_the_same_class_count():
    pipeline = ClassificationPipeline(
        Model({"model": Brightness()}),
        class_map={0: "forest", 1: "cropland", 2: "water"},
    )

    with pytest.raises(ValueError, match="expected logits shaped"):
        pipeline(rasters=build_scene(times=None), device="cpu")


def test_model_receives_prepared_pixel_dtype_and_integer_dates():
    class Classifier(Module):
        in_keys = ["optical", "day_of_year"]
        out_keys = ["logits"]
        context = {
            "day_of_year": read_day_of_year,
        }

        def __init__(self):
            super().__init__()
            self.projection = nn.Linear(2, 2)

        @dispatch(auto_batch_size=False)
        def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
            optical = tensordict[self.in_keys[0]]
            day = tensordict[self.in_keys[1]]
            assert optical.dtype == torch.float64
            assert day.dtype == torch.int64
            assert day.tolist() == [[154]]
            tensordict[self.out_keys[0]] = self.projection(
                optical.float().mean(dim=(-2, -1))
            )
            return tensordict

    model = Model({"model": Classifier()})
    pipeline = ClassificationPipeline(model, class_map=CLASS_MAP)
    image = build_scene().isel(time=0).astype("float64")

    output = pipeline(rasters={"optical": image}, device="cpu")
    assert len(output.classifications) == 1
