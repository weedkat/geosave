"""Object detections keep the source grid, class identity and observation bounds."""

import geopandas as gpd
import numpy as np
import pytest
import torch
from affine import Affine
from geopandas.testing import assert_geodataframe_equal
from odc.geo.geobox import GeoBox
from shapely.geometry import Polygon
from torch import nn

import geosave as gs
from geosave.ml import Pipeline, PipelineData
from geosave.ml.torch import DetectionPredictor, ModelChain
from geosave.ml.torch.typing import Image
from tests.geodata.raster.sampling.conftest import DATES, build_scene

CLASS_MAP = {0: "barn", 1: "house"}


class Buildings(nn.Module):
    """Report the same barn on both chips and a second class on one chip."""

    outputs = ("detections",)

    def forward(self, image: Image) -> list[dict[str, torch.Tensor]]:
        outputs = []
        for pixels in image:
            left = int(pixels[0, 0, 0]) % 10
            if left == 0:
                boxes = [[2, 1, 4, 3], [2, 1, 4, 3]]
                scores = [0.8, 0.7]
                labels = [0, 1]
            else:
                # The last box lies entirely in padding.
                boxes = [[0, 1, 2, 3], [2, 2, 4, 4], [3, 0, 4, 1]]
                scores = [0.9, 0.6, 0.95]
                labels = [0, 0, 0]
            outputs.append(
                {
                    "boxes": torch.tensor(boxes, dtype=torch.float32),
                    "scores": torch.tensor(scores),
                    "labels": torch.tensor(labels),
                }
            )
        return outputs


def test_duplicates_merge_per_date_and_class_across_batches(tmp_path):
    image = build_scene().isel(time=slice(0, 2), y=slice(0, 4), x=slice(0, 5))
    data = PipelineData({"image": image}, metadata={"area": "farm"})
    chain = ModelChain.from_config(
        {"detector": {"class_path": f"{__name__}.Buildings"}}
    )
    predictor = DetectionPredictor(
        CLASS_MAP, gs.Chipping(4, overlap=2), score_threshold=0.65
    )
    pipeline = Pipeline(chain, predictor)

    result = pipeline(data, device="cpu", batch_size=1)

    assert result.metadata == data.metadata
    objects = result.prediction
    assert isinstance(objects, gpd.GeoDataFrame)
    assert objects.gs.crs == image.gs.crs
    assert objects.class_id.tolist() == [0, 1, 0, 1]
    assert objects.class_name.tolist() == ["barn", "house", "barn", "house"]
    assert objects.score.tolist() == pytest.approx([0.9, 0.7, 0.9, 0.7])
    np.testing.assert_array_equal(objects.start_datetime.values, DATES[:2].repeat(2))
    assert objects.gs.timespan == (DATES[0], DATES[1])
    footprint = image.gs.geobox[1:3, 2:4].extent.geom
    assert all(polygon.equals(footprint) for polygon in objects.geometry)

    pipeline.save_pretrained(tmp_path / "release")
    loaded = Pipeline.from_pretrained(tmp_path / "release", local_files_only=True)
    restored = loaded(data, device="cpu", batch_size=2).prediction
    assert isinstance(restored, gpd.GeoDataFrame)
    assert_geodataframe_equal(restored, objects)


def test_a_partial_box_is_clipped_before_transforming_all_four_corners():
    transform = Affine(10, 2, 100, 1, -10, 200)
    grid = GeoBox((4, 5), transform, "EPSG:32633")
    image = build_scene(grid, times=None)
    predictor = DetectionPredictor(CLASS_MAP, gs.Chipping(4, overlap=2))
    pipeline = Pipeline(ModelChain(detector=Buildings()), predictor)

    objects = pipeline(PipelineData({"image": image}), device="cpu").prediction

    assert isinstance(objects, gpd.GeoDataFrame)
    assert objects.gs.timespan is None
    assert len(objects) == 3
    expected = Polygon(
        [transform * (4, 2), transform * (5, 2), transform * (5, 4), transform * (4, 4)]
    )
    assert objects.geometry.iloc[2].equals(expected)


def test_no_surviving_detections_returns_an_empty_geodataframe_with_crs():
    image = build_scene(times=None).isel(x=slice(0, 4), y=slice(0, 4))
    predictor = DetectionPredictor(CLASS_MAP, gs.Chipping(4), score_threshold=0.99)
    pipeline = Pipeline(ModelChain(detector=Buildings()), predictor)

    objects = pipeline(PipelineData({"image": image}), device="cpu").prediction

    assert isinstance(objects, gpd.GeoDataFrame)
    assert objects.empty
    assert objects.gs.crs == image.gs.crs
    assert set(objects.columns) == {"class_id", "class_name", "score", "geometry"}
