"""A two-chip map with a known overlap, class counts and validation loss."""

import numpy as np
import pytest
import torch
from lightning import Trainer
from odc.geo.geobox import GeoBox

import geosave as gs
from geosave.ml import AutoPipeline
from geosave.ml.torch import Module
from geosave.ml.torch.tasks.segmentation.supervised import (
    SemSegDataModule,
    SemSegModule,
)
from tests.conftest import build_dataset


class ChipClassifier(Module):
    """Return (2, 0) over the left chip and (0, 4) over the right chip."""

    in_keys = [
        "image",
    ]
    out_keys = [
        "logits",
    ]

    def forward(self, image):
        left_column = image.tensor[:, 0, 0, 0]
        logits = torch.stack((2 - 2 * left_column, 4 * left_column), dim=1)
        return logits[:, :, None, None].expand(-1, -1, 2, 2)


def build_evaluation(tmp_path):
    grid = GeoBox.from_bbox((0, 0, 30, 20), crs="EPSG:32633", resolution=10)
    values = np.array([[0, 1, 2], [0, 1, 2]], dtype="uint8")
    target = np.array([[0, 1, 1], [0, 0, 255]], dtype="uint8")
    ignored = np.full_like(target, 255)

    for name, pixels in [("image", values), ("target", target), ("ignored", ignored)]:
        raster = build_dataset({"band1": (("y", "x"), pixels)}, grid)
        if name != "image":
            raster["band1"].gs.nodata = 255
        raster.gs.to_cog(tmp_path / f"{name}.tif")

    table = tmp_path / "tiles.csv"
    table.write_text(
        "image,target,split\n"
        "image.tif,target.tif,val\n"
        "image.tif,ignored.tif,val\n"
        "image.tif,target.tif,test\n"
    )
    data = SemSegDataModule(
        str(table),
        raster_columns=["image"],
        preprocessing=[],
        nodata=-100,
        remap={0: 0, 1: 1, 255: -100},
        class_map={0: "low", 1: "high"},
        chip_size=2,
        chip_overlap=1,
        batch_size=1,
    )
    model = Module.from_config(
        {
            "modules": {"classifier": {"class_path": f"{__name__}.ChipClassifier"}},
        }
    )
    module = SemSegModule(model, num_classes=2, nodata=-100)
    return data, module


def test_validation_and_test_merge_logits_and_count_each_labelled_pixel_once(tmp_path):
    data, module = build_evaluation(tmp_path)
    trainer = Trainer(
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    (val,) = trainer.validate(module, datamodule=data, verbose=False)
    (test,) = trainer.test(module, datamodule=data, verbose=False)

    # In the middle column class 1 wins by one logit.
    for split, scores in [("val", val), ("test", test)]:
        assert scores[f"{split}_accuracy_micro"] == pytest.approx(4 / 5)
        assert scores[f"{split}_iou_0"] == pytest.approx(2 / 3)
        assert scores[f"{split}_iou_1"] == pytest.approx(2 / 3)

    expected = torch.tensor([[[[2.0, 1.0, 0.0]] * 2, [[0.0, 2.0, 4.0]] * 2]])
    output = AutoPipeline.from_training(module, data)(
        rasters={"image": gs.open_raster(tmp_path / "image.tif")},
        device="cpu",
    )
    np.testing.assert_array_equal(output.logits, expected[0])
    target = torch.tensor([[[0, 1, 1], [0, 0, -100]]])
    assert val["val_loss"] == pytest.approx(module.criterion(expected, target).item())


def test_validation_batches_chips_within_each_source_and_scores_different_sizes(
    tmp_path,
):
    data, module = build_evaluation(tmp_path)
    data.batch_size = 3
    grid = GeoBox.from_bbox((0, 0, 20, 20), crs="EPSG:32633", resolution=10)
    pixels = np.zeros((2, 2), dtype="uint8")
    build_dataset({"band1": (("y", "x"), pixels)}, grid).gs.to_cog(
        tmp_path / "small.tif"
    )
    with (tmp_path / "tiles.csv").open("a") as table:
        table.write("small.tif,small.tif,val\n")

    trainer = Trainer(
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    (scores,) = trainer.validate(module, datamodule=data, verbose=False)

    # The ignored row contributes neither pixels nor a term to the loss.
    assert len(data.val_dataloader()) == 3
    assert scores["val_accuracy_micro"] == pytest.approx(8 / 9)
    large = torch.tensor([[[[2.0, 1.0, 0.0]] * 2, [[0.0, 2.0, 4.0]] * 2]])
    large_target = torch.tensor([[[0, 1, 1], [0, 0, -100]]])
    small = torch.tensor([[[[2.0] * 2] * 2, [[0.0] * 2] * 2]])
    small_target = torch.zeros((1, 2, 2), dtype=torch.int64)
    expected = (
        module.criterion(large, large_target) + module.criterion(small, small_target)
    ) / 2
    assert scores["val_loss"] == pytest.approx(expected.item())


def test_partial_validation_scores_complete_sources(tmp_path):
    data, module = build_evaluation(tmp_path)
    trainer = Trainer(
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        limit_val_batches=1,
    )
    (scores,) = trainer.validate(module, datamodule=data, verbose=False)
    assert scores["val_accuracy_micro"] == pytest.approx(4 / 5)


def test_repeated_testing_starts_with_empty_metrics(tmp_path):
    data, module = build_evaluation(tmp_path)
    trainer = Trainer(
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    trainer.test(module, datamodule=data, verbose=False)

    # The retry has a perfect target. Any stale counts would lower accuracy.
    grid = GeoBox.from_bbox((0, 0, 30, 20), crs="EPSG:32633", resolution=10)
    labels = np.array([[0, 1, 1], [0, 1, 1]], dtype="uint8")
    target = build_dataset({"band1": (("y", "x"), labels)}, grid)
    target.gs.to_cog(tmp_path / "retry.tif")
    (tmp_path / "tiles.csv").write_text(
        "image,target,split\nimage.tif,retry.tif,test\n"
    )

    (scores,) = trainer.test(module, datamodule=data, verbose=False)
    assert scores["test_accuracy_micro"] == 1.0


def test_explicitly_requested_evaluation_requires_rows_for_that_split(tmp_path):
    data, module = build_evaluation(tmp_path)
    (tmp_path / "tiles.csv").write_text(
        "image,target,split\nimage.tif,target.tif,train\n"
    )
    trainer = Trainer(
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    with pytest.raises(ValueError, match="no rows for split 'test'"):
        trainer.test(module, datamodule=data, verbose=False)
