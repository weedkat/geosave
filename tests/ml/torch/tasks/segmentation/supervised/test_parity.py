"""A reloaded pipeline sees the supervised Dataset's unaugmented inputs."""

from types import SimpleNamespace

import numpy as np
import torch
import xarray as xr
from torch import nn
from torch.utils.data import DataLoader

import geosave as gs
from geosave.ml import (
    AutoPipeline,
    MaskAndScale,
    Rename,
    SelectBands,
)
from geosave.ml.torch import Module, SegmentationPipeline
from geosave.ml.torch.tasks.segmentation.supervised import SemSegDataset, SemSegModule
from tests.geodata.raster.scene import build_scene


class PixelClassifier(Module):
    """Record the inputs and classify the first band with a fixed threshold."""

    in_keys = ["image"]
    out_keys = [
        "logits",
    ]

    def __init__(self):
        super().__init__()
        self.threshold = nn.Parameter(torch.tensor([49.25]))

    def forward(self, image):
        self.received = image.tensor, image.centroid, image.day_of_year
        score = image.tensor[:, 0] - self.threshold
        return torch.stack((-score, score), dim=1)


def test_reloaded_pipeline_receives_the_same_pixels_and_context_at_each_chip(tmp_path):
    scene = build_scene().isel(time=0)
    target = (scene.nir > 49.25).astype("uint8")
    scene.gs.to_cog(tmp_path / "scene.tif")
    target.rename("class_id").gs.to_cog(tmp_path / "target.tif")

    model = Module.from_config(
        {
            "modules": {"classifier": {"class_path": f"{__name__}.PixelClassifier"}},
        }
    )
    preprocessing = [
        SelectBands(bands=["nir", "red"], targets=["s2"]),
        MaskAndScale(targets=["s2"]),
        Rename(mapping={"s2": "image"}),
    ]
    class_map = {0: "low", 1: "high"}
    pipeline = SegmentationPipeline(
        model,
        source_keys=["s2"],
        preprocessing=preprocessing,
        class_map=class_map,
        chip_size=6,
        chip_overlap=2,
        nodata=255,
    )

    chips = SemSegDataset(
        [{"s2": str(tmp_path / "scene.tif")}],
        [str(tmp_path / "target.tif")],
        preprocessing=preprocessing,
        remap=None,
        raster_keys=["image"],
    )
    images, _ = next(iter(DataLoader(chips, batch_size=1)))
    module = SemSegModule(model, num_classes=2, nodata=255)
    data = SimpleNamespace(
        chip_size=pipeline.chip_size,
        chip_overlap=pipeline.chip_overlap,
        chip_padding=pipeline.chip_padding,
        merge_window=pipeline.merge_window,
        batch_size=3,
    )
    module.trainer = SimpleNamespace(datamodule=data)  # type: ignore[assignment]
    batches = []
    model.register_forward_hook(lambda _, args, output: batches.append(output.shape[0]))
    logits = module.predict_chipped(images)
    assert batches == [3, 1]
    chipper = gs.TensorChipper(images["image"], size=6, overlap=2)
    pixels = torch.cat([chip.tensor for chip in chipper])
    assert pixels[:, 0, 0, 0].tolist() == [0.5, 4.5, 40.5, 44.5]

    pipeline.save_pretrained(tmp_path / "release")
    released = AutoPipeline.from_pretrained(tmp_path / "release", local_files_only=True)
    assert isinstance(released, SegmentationPipeline)
    assert released.source_keys == ["s2"]
    observation = gs.open_raster(tmp_path / "scene.tif")
    output = released(rasters=observation, device="cpu", batch_size=4)
    class_ids = output.class_ids
    np.testing.assert_allclose(output.logits, logits.detach().numpy(), atol=1e-5)

    assert isinstance(released.model, Module)
    classifier = released.model["classifier"]
    assert isinstance(classifier, PixelClassifier)
    image, centroid, day_of_year = classifier.received
    torch.testing.assert_close(image, pixels)
    torch.testing.assert_close(centroid, torch.cat([chip.centroid for chip in chipper]))
    torch.testing.assert_close(
        day_of_year, torch.cat([chip.day_of_year for chip in chipper])
    )

    assert isinstance(class_ids, xr.DataArray)
    np.testing.assert_array_equal(class_ids.values, target.values[None])
    np.testing.assert_array_equal(class_ids.time.values, [scene.time.values[()]])
    assert class_ids.gs.geobox == scene.gs.geobox
    assert class_ids.gs.nodata == 255
    assert class_ids.gs.class_map == class_map


class SensorDates(Module):
    """Expose the two acquisition days as logit bands for a paired sample."""

    in_keys = ["optical", "radar"]
    out_keys = ["logits"]

    def forward(self, optical, radar):
        self.centre = optical.centroid
        days = torch.cat([optical.day_of_year, radar.day_of_year], dim=1)
        return days[:, :, None, None].float().expand(-1, -1, *optical.tensor.shape[-2:])


def test_sensor_dates_survive_training_and_pipeline_release(tmp_path):
    scene = build_scene()
    paths = {}
    for name, index in [("s2", 0), ("s1", 1)]:
        path = tmp_path / f"{name}.tif"
        scene.isel(time=index).gs.to_cog(path)
        paths[name] = str(path)

    target = (scene.red.isel(time=0) > 50).astype("uint8")
    target.gs.to_cog(tmp_path / "target.tif")

    model = Module.from_config(
        {
            "modules": {
                "classifier": {
                    "class_path": f"{__name__}.SensorDates",
                }
            },
        }
    )
    preprocessing = [Rename(mapping={"s2": "optical", "s1": "radar"})]
    pipeline = SegmentationPipeline(
        model,
        preprocessing=preprocessing,
        class_map={0: "land", 1: "water"},
        chip_size=10,
        temporal_freq="MS",
        nodata=255,
    )
    dataset = SemSegDataset(
        [paths],
        [str(tmp_path / "target.tif")],
        preprocessing=preprocessing,
        remap=None,
        raster_keys=["optical", "radar"],
    )
    images, _ = next(iter(DataLoader(dataset, batch_size=1)))
    module = SemSegModule(model, num_classes=2, nodata=255)
    logits = module(**images)
    assert logits[0, :, 0, 0].tolist() == [154, 164]

    pipeline.save_pretrained(tmp_path / "release")
    released = AutoPipeline.from_pretrained(tmp_path / "release", local_files_only=True)
    assert isinstance(released, SegmentationPipeline)
    rasters = {name: gs.open_raster(path) for name, path in paths.items()}
    output = released(rasters=rasters, device="cpu")

    np.testing.assert_array_equal(output.logits[0, :, 0, 0], [154, 164])
    assert isinstance(released.model, Module)
    classifier = released.model["classifier"]
    assert isinstance(classifier, SensorDates)
    torch.testing.assert_close(classifier.centre, images["optical"].centroid)
