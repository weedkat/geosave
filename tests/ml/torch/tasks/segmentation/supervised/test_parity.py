"""A reloaded pipeline sees the supervised Dataset's unaugmented inputs."""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

import geosave as gs
from geosave.geodata.raster.context.typing import Centroid, DayOfYear
from geosave.ml import (
    MaskAndScale,
    Pipeline,
    PipelineData,
    Preprocessor,
    SelectBands,
    Stack,
)
from geosave.ml.torch import ModelChain, SegmentationPredictor
from geosave.ml.torch.tasks.segmentation.supervised import SemSegDataset
from geosave.ml.torch.typing import Image
from tests.geodata.raster.sampling.conftest import build_scene


class PixelClassifier(nn.Module):
    """Record the inputs and classify the first band with a fixed threshold."""

    inputs = ("image", "centroid", "day_of_year")
    outputs = ("logits",)

    def __init__(self):
        super().__init__()
        self.threshold = nn.Parameter(torch.tensor([49.25]))

    def forward(
        self,
        image: Image,
        centroid: Centroid[torch.Tensor],
        day_of_year: DayOfYear[torch.Tensor],
    ) -> torch.Tensor:
        self.received = image, centroid, day_of_year
        score = image[:, 0] - self.threshold
        return torch.stack((-score, score), dim=1)


def test_reloaded_pipeline_receives_the_same_pixels_and_context_at_each_chip(tmp_path):
    scene = build_scene().isel(time=0)
    target = (scene.nir > 49.25).astype("uint8")
    gs.io.write_cog(scene, tmp_path / "scene.tif")
    gs.io.write_cog(target.to_dataset(name="class_id"), tmp_path / "target.tif")

    model = ModelChain.from_config(
        {"classifier": {"class_path": f"{__name__}.PixelClassifier"}}
    )
    preprocessor = Preprocessor(
        [
            SelectBands(["nir", "red"], targets=["s2"]),
            MaskAndScale(targets=["s2"]),
            Stack(output="image", inputs=["s2"]),
        ]
    )
    class_map = {0: "low", 1: "high"}
    predictor = SegmentationPredictor(class_map, gs.Chipping(6, overlap=2), nodata=255)

    chips = SemSegDataset(
        [{"s2": str(tmp_path / "scene.tif")}],
        [str(tmp_path / "target.tif")],
        preprocessor=preprocessor,
        remap=None,
        predictor=predictor,
        pixel_inputs=model.pixel_inputs,
        context_inputs=model.context_inputs,
    )
    assert len(chips) == 4
    pixels, context, _, indexes = next(iter(DataLoader(chips, batch_size=4)))
    assert indexes.tolist() == [0, 1, 2, 3]
    assert pixels["image"][:, 0, 0, 0].tolist() == [0.5, 4.5, 40.5, 44.5]

    pipeline = Pipeline(model, predictor, preprocessor=preprocessor)
    pipeline.save_pretrained(tmp_path / "release")
    released = Pipeline.from_pretrained(tmp_path / "release", local_files_only=True)
    data = PipelineData({"s2": gs.open_raster(tmp_path / "scene.tif")})
    prediction = released(data, device="cpu", batch_size=4).prediction

    assert isinstance(released.model, ModelChain)
    classifier = released.model.classifier
    assert isinstance(classifier, PixelClassifier)
    image, centroid, day_of_year = classifier.received
    torch.testing.assert_close(image, pixels["image"])
    torch.testing.assert_close(centroid, context["centroid"])
    torch.testing.assert_close(day_of_year, context["day_of_year"])

    assert prediction is not None
    class_ids = prediction.class_id
    np.testing.assert_array_equal(class_ids.values, target.values[None])
    np.testing.assert_array_equal(class_ids.time.values, [scene.time.values[()]])
    assert class_ids.gs.geobox == scene.gs.geobox
    assert class_ids.gs.nodata == 255
    assert class_ids.gs.flags.class_map == class_map
