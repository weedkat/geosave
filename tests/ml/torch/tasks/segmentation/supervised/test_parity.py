"""A reloaded pipeline sees the supervised Dataset's unaugmented inputs."""

import numpy as np
import torch
import xarray as xr
from tensordict import TensorDictBase
from tensordict.nn import dispatch
from torch import nn
from torch.utils.data import DataLoader

import geosave as gs
from geosave.geodata.raster.context.spatial import read_centroid
from geosave.geodata.raster.context.temporal import read_day_of_year
from geosave.ml import (
    AutoPipeline,
    MaskAndScale,
    RasterPreprocessor,
    SelectBands,
    Stack,
)
from geosave.ml.torch import Model, Module, SegmentationPipeline
from geosave.ml.torch.tasks.segmentation.supervised import SemSegDataset
from tests.geodata.raster.sampling.conftest import build_scene


class PixelClassifier(Module):
    """Record the inputs and classify the first band with a fixed threshold."""

    in_keys = ["image", "centroid", "day_of_year"]
    out_keys = [
        "logits",
    ]

    def __init__(self):
        super().__init__()
        self.threshold = nn.Parameter(torch.tensor([49.25]))

    context = {
        "centroid": read_centroid,
        "day_of_year": read_day_of_year,
    }

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        image = tensordict[self.in_keys[0]]
        centroid = tensordict[self.in_keys[1]]
        day_of_year = tensordict[self.in_keys[2]]
        self.received = image, centroid, day_of_year
        score = image[:, 0] - self.threshold
        tensordict[self.out_keys[0]] = torch.stack((-score, score), dim=1)
        return tensordict


def test_reloaded_pipeline_receives_the_same_pixels_and_context_at_each_chip(tmp_path):
    scene = build_scene().isel(time=0)
    target = (scene.nir > 49.25).astype("uint8")
    scene.gs.to_cog(tmp_path / "scene.tif")
    target.rename("class_id").gs.to_cog(tmp_path / "target.tif")

    model = Model.from_config(
        {
            "modules": {"classifier": {"class_path": f"{__name__}.PixelClassifier"}},
        }
    )
    preprocessor = RasterPreprocessor(
        [
            SelectBands(["nir", "red"], targets=["s2"]),
            MaskAndScale(targets=["s2"]),
            Stack(output="image", inputs=["s2"]),
        ],
        outputs=["image"],
    )
    class_map = {0: "low", 1: "high"}
    pipeline = SegmentationPipeline(
        model,
        preprocessor=preprocessor,
        class_map=class_map,
        chip_size=6,
        chip_overlap=2,
        nodata=255,
    )

    chips = SemSegDataset(
        [{"s2": str(tmp_path / "scene.tif")}],
        [str(tmp_path / "target.tif")],
        preprocessor=preprocessor,
        remap=None,
        chip_size=pipeline.chip_size,
        chip_overlap=pipeline.chip_overlap,
        context_readers=model.context,
    )
    assert len(chips) == 4
    pixels, context, indexes = next(iter(DataLoader(chips, batch_size=4)))
    assert indexes.tolist() == [0, 1, 2, 3]
    assert pixels["image"][:, 0, 0, 0].tolist() == [0.5, 4.5, 40.5, 44.5]

    pipeline.save_pretrained(tmp_path / "release")
    released = AutoPipeline.from_pretrained(tmp_path / "release", local_files_only=True)
    assert isinstance(released, SegmentationPipeline)
    data = {"s2": gs.open_raster(tmp_path / "scene.tif")}
    class_ids = released(rasters=data, device="cpu", batch_size=4).class_ids

    assert isinstance(released.model, Model)
    classifier = released.model["classifier"]
    assert isinstance(classifier, PixelClassifier)
    image, centroid, day_of_year = classifier.received
    torch.testing.assert_close(image, pixels["image"])
    torch.testing.assert_close(centroid, context["centroid"])
    torch.testing.assert_close(day_of_year, context["day_of_year"])

    assert isinstance(class_ids, xr.DataArray)
    np.testing.assert_array_equal(class_ids.values, target.values[None])
    np.testing.assert_array_equal(class_ids.time.values, [scene.time.values[()]])
    assert class_ids.gs.geobox == scene.gs.geobox
    assert class_ids.gs.nodata == 255
    assert class_ids.gs.flags.class_map == class_map


def optical_day(sample):
    return read_day_of_year(sample["optical"])


def radar_day(sample):
    return read_day_of_year(sample["radar"])


class SensorDates(Module):
    """Expose the two acquisition days as logit bands for a paired sample."""

    in_keys = ["optical", "radar", "optical_day", "radar_day", "centroid"]
    context = {
        "optical_day": optical_day,
        "radar_day": radar_day,
        "centroid": read_centroid,
    }
    out_keys = [
        "logits",
    ]

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        optical = tensordict[self.in_keys[0]]
        optical_day = tensordict[self.in_keys[2]]
        radar_day = tensordict[self.in_keys[3]]
        centroid = tensordict[self.in_keys[4]]
        self.centre = centroid
        days = torch.cat([optical_day, radar_day], dim=1)
        tensordict[self.out_keys[0]] = (
            days[:, :, None, None].float().expand(-1, -1, *optical.shape[-2:])
        )
        return tensordict


def test_sensor_dates_survive_training_and_pipeline_release(tmp_path):
    scene = build_scene()
    paths = {}
    for name, index in [("s2", 0), ("s1", 1)]:
        path = tmp_path / f"{name}.tif"
        scene.isel(time=index).gs.to_cog(path)
        paths[name] = str(path)

    target = (scene.red.isel(time=0) > 50).astype("uint8")
    target.gs.to_cog(tmp_path / "target.tif")

    model = Model.from_config(
        {
            "modules": {
                "classifier": {
                    "class_path": f"{__name__}.SensorDates",
                }
            },
        }
    )
    preprocessor = RasterPreprocessor(outputs={"s2": "optical", "s1": "radar"})
    pipeline = SegmentationPipeline(
        model,
        preprocessor=preprocessor,
        class_map={0: "land", 1: "water"},
        chip_size=10,
        temporal_freq="MS",
        nodata=255,
    )
    dataset = SemSegDataset(
        [paths],
        [str(tmp_path / "target.tif")],
        preprocessor=preprocessor,
        remap=None,
        chip_size=pipeline.chip_size,
        chip_overlap=pipeline.chip_overlap,
        context_readers=model.context,
    )
    _, context, _ = dataset[0]
    assert context["optical_day"].tolist() == [154]
    assert context["radar_day"].tolist() == [164]

    pipeline.save_pretrained(tmp_path / "release")
    released = AutoPipeline.from_pretrained(tmp_path / "release", local_files_only=True)
    assert isinstance(released, SegmentationPipeline)
    assert list(released.raster_sources) == ["s2", "s1"]
    rasters = {name: gs.open_raster(path) for name, path in paths.items()}
    output = released(rasters=rasters, device="cpu")

    np.testing.assert_array_equal(output.logits[0, :, 0, 0], [154, 164])
    assert isinstance(released.model, Model)
    classifier = released.model["classifier"]
    assert isinstance(classifier, SensorDates)
    torch.testing.assert_close(classifier.centre[0], context["centroid"])
