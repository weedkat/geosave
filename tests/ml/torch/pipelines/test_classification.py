"""Classification predicts one class for a whole temporal group."""

import geopandas as gpd
import numpy as np
import pytest
import torch
from geopandas.testing import assert_geodataframe_equal
from torch import nn

import geosave as gs
from geosave.ml.torch import (
    ClassificationOutput,
    ClassificationPipeline,
    ModelBuilder,
    Module,
)
from tests.geodata.raster.scene import DATES, build_scene

CLASS_MAP = {0: "forest", 1: "cropland"}


class Brightness(Module):
    in_keys = ["image"]
    out_keys = ["logits"]

    def forward(self, image):
        score = image.tensor[:, 0].mean(dim=(-2, -1)) / 100 - 1
        return torch.stack((-score, score), dim=1)


class Season(Module):
    in_keys = ["image"]
    out_keys = ["logits"]

    def forward(self, image):
        day_of_year = image.day_of_year
        score = (day_of_year[:, 0] - 200).float() / 100 + image.tensor[
            :, 0, 0, 0, 0
        ] / 1000
        return torch.stack((-score, score), dim=1)


def test_timeless_classification_returns_one_class_for_the_full_extent(tmp_path):
    image = build_scene(times=None).isel(x=slice(0, 8))
    pipeline = ClassificationPipeline(
        ModelBuilder().add("model", Brightness()).build(),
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

    path = result.to_geoparquet(tmp_path / "areas.parquet")
    assert_geodataframe_equal(gs.open_vector(path), prediction)


def test_batches_preserve_dates_and_ignore_auxiliary_rasters():
    image = build_scene().isel(time=slice(0, 3))
    data = {"image": image, "unused": build_scene().isel(x=slice(0, 2))}
    pipeline = ClassificationPipeline(
        ModelBuilder().add("model", Brightness()).build(),
        class_map=CLASS_MAP,
        preprocessing=[],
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
        ModelBuilder().add("model", Season()).build(),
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
    timespan = prediction.gs.timespan
    assert timespan is not None
    assert tuple(timespan) == (DATES[2], DATES[7])
    np.testing.assert_array_equal(prediction.start_datetime.values, DATES[[2, 5]])
    np.testing.assert_array_equal(prediction.end_datetime.values, DATES[[4, 7]])


def test_classifier_and_legend_must_have_the_same_class_count():
    pipeline = ClassificationPipeline(
        ModelBuilder().add("model", Brightness()).build(),
        class_map={0: "forest", 1: "cropland", 2: "water"},
    )

    with pytest.raises(ValueError, match="expected logits shaped"):
        pipeline(rasters=build_scene(times=None), device="cpu")


def test_model_receives_float32_pixels_and_integer_dates():
    class Classifier(Module):
        in_keys = ["optical"]
        out_keys = ["logits"]

        def __init__(self):
            super().__init__()
            self.projection = nn.Linear(2, 2)

        def forward(self, optical):
            day_of_year = optical.day_of_year
            assert optical.tensor.dtype == torch.float32
            assert day_of_year.dtype == torch.int64
            assert day_of_year.tolist() == [[154]]
            return self.projection(optical.tensor.mean(dim=(-2, -1)))

    model = ModelBuilder().add("model", Classifier()).build()
    pipeline = ClassificationPipeline(model, class_map=CLASS_MAP)
    image = build_scene().isel(time=0).astype("float64")

    with pytest.raises(KeyError, match="Missing model raster inputs.*optical"):
        pipeline(rasters={"image": image}, device="cpu")
    output = pipeline(rasters=image, device="cpu")
    assert len(output.classifications) == 1


def test_wrapped_network_and_dated_input_share_one_raster():
    class DatedHead(Module):
        in_keys = ["image", "features"]
        opt_in_keys = ("day",)
        out_keys = ["logits"]

        def forward(self, image, features, day=None):
            if day is None:
                day = image.day_of_year
            score = features.mean(dim=(1, 2, 3)) + day[:, 0]
            return torch.stack([-score, score], dim=1)

    builder = ModelBuilder()
    builder.add(
        "pool", Module(nn.AvgPool2d(2), in_keys=["image"], out_keys=["features"])
    )
    builder.add("head", DatedHead)
    model = builder.build()
    pipeline = ClassificationPipeline(model, class_map=CLASS_MAP)

    scene = build_scene().isel(time=0).astype("float32")
    prediction = pipeline(rasters=scene, device="cpu")

    assert model.required_in_keys == ["image"]
    assert prediction.classifications.class_id.item() == 1


def test_standalone_module_pipeline_round_trip(tmp_path):
    pipeline = ClassificationPipeline(Brightness(), class_map=CLASS_MAP)
    pipeline.save_pretrained(tmp_path)
    restored = ClassificationPipeline.from_pretrained(tmp_path, local_files_only=True)

    assert isinstance(restored.model, Brightness)
    image = build_scene(times=None).isel(x=slice(0, 8))
    output = restored(rasters={"image": image}, device="cpu")
    assert output.classifications.class_name.item() == "forest"
