"""Whole images, multiple sensors and temporal context paired with scalar targets."""

import dask.config
import numpy as np
import pytest
import torch

import geosave as gs
from geosave.geodata.raster.context.spatial import read_centroid
from geosave.geodata.raster.context.temporal import read_day_of_year
from geosave.ml import Preprocessor
from geosave.ml.torch import ClassificationPredictor
from geosave.ml.torch.tasks.classification.supervised import ClassificationDataset
from tests.geodata.conftest import _refuse
from tests.geodata.raster.sampling.conftest import build_scene

CLASS_MAP = {0: "forest", 1: "cropland"}


def test_one_label_describes_both_sensors_over_the_entire_image(tmp_path):
    image = build_scene(times=None).isel(y=slice(0, 6))
    paths = {"s1": str(tmp_path / "s1.tif"), "s2": str(tmp_path / "s2.tif")}
    gs.io.write_cog(image[["red"]].rename(red="vv"), paths["s1"])
    gs.io.write_cog(image, paths["s2"])

    with dask.config.set(scheduler=_refuse):
        dataset = ClassificationDataset(
            [paths],
            [1],
            preprocessor=Preprocessor([]),
            predictor=ClassificationPredictor(CLASS_MAP),
            pixel_inputs=("s1", "s2"),
            context_inputs={"centroid": read_centroid},
        )

    assert len(dataset) == 1
    pixels, context, target = dataset[0]
    assert pixels["s1"].shape == (1, 6, 10)
    assert pixels["s2"].shape == (2, 6, 10)
    np.testing.assert_array_equal(pixels["s2"][1], image.nir.values)
    np.testing.assert_allclose(context["centroid"], read_centroid(image))
    assert target.shape == ()
    assert target.dtype == torch.long
    assert target.item() == 1


def test_training_needs_one_temporal_sample_per_target(tmp_path):
    image = build_scene().isel(time=[0, 3])
    path = tmp_path / "series.nc"
    image.gs.to_netcdf(path)

    with pytest.raises(ValueError, match="one temporal sample.*got 2"):
        ClassificationDataset(
            [{"image": str(path)}],
            [0],
            preprocessor=Preprocessor([]),
            predictor=ClassificationPredictor(CLASS_MAP),
            pixel_inputs=("image",),
            context_inputs={},
        )

    dataset = ClassificationDataset(
        [{"image": str(path)}],
        [0],
        preprocessor=Preprocessor([]),
        predictor=ClassificationPredictor(CLASS_MAP, gs.Sampling("MS", size=2)),
        pixel_inputs=("image",),
        context_inputs={"day_of_year": read_day_of_year},
    )
    pixels, context, target = dataset[0]
    assert pixels["image"].shape == (2, 2, 10, 10)
    assert context["day_of_year"].tolist() == [154, 189]
    assert target.item() == 0


@pytest.mark.parametrize("target", [2, 0.5, "forest"])
def test_only_integer_class_ids_in_the_legend_are_targets(target):
    with pytest.raises(ValueError, match="integer class ID"):
        ClassificationDataset(
            [{"image": "forest.tif"}],
            [target],
            preprocessor=Preprocessor([]),
            predictor=ClassificationPredictor(CLASS_MAP),
            pixel_inputs=("image",),
            context_inputs={},
        )
