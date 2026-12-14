"""A two-chip map with a known overlap, class counts and validation loss."""

import numpy as np
import pytest
import torch
from lightning import Trainer
from odc.geo.geobox import GeoBox
from torch import nn
from torch.utils.data import DataLoader

import geosave as gs
from geosave.ml.torch import ModelChain
from geosave.ml.torch.tasks.segmentation.supervised import (
    SemSegDataModule,
    SemSegModule,
)
from geosave.ml.torch.typing import Image
from tests.conftest import build_dataset


class ChipClassifier(nn.Module):
    """Return (2, 0) over the left chip and (0, 4) over the right chip."""

    inputs = ("image",)
    outputs = ("logits",)

    def forward(self, image: Image) -> torch.Tensor:
        left_column = image[:, 0, 0, 0]
        logits = torch.stack((2 - 2 * left_column, 4 * left_column), dim=1)
        return logits[:, :, None, None].expand(-1, -1, 2, 2)


def build_evaluation(tmp_path, *, unlabelled=False):
    grid = GeoBox.from_bbox((0, 0, 30, 20), crs="EPSG:32633", resolution=10)
    values = np.array([[0, 1, 2], [0, 1, 2]], dtype="uint8")
    target = np.array([[0, 1, 1], [0, 0, 255]], dtype="uint8")
    ignored = np.full_like(target, 255)
    if unlabelled:
        target = ignored

    for name, pixels in [("image", values), ("target", target), ("ignored", ignored)]:
        raster = build_dataset({"band1": (("y", "x"), pixels)}, grid)
        gs.io.write_cog(raster, tmp_path / f"{name}.tif")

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
        nodata=255,
        class_map={0: "low", 1: "high"},
        thresholds={1: 0.8},
        chipping=gs.Chipping(2, overlap=1),
        batch_size=1,
    )
    chain = ModelChain.from_config(
        {"classifier": {"class_path": f"{__name__}.ChipClassifier"}}
    )
    module = SemSegModule(chain, num_classes=2, nodata=255)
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

    # In the middle column class 1 wins by one logit. The release's
    # confidence threshold would withhold this column from the map.
    for split, scores in [("val", val), ("test", test)]:
        assert scores[f"{split}_accuracy_micro"] == pytest.approx(4 / 5)
        assert scores[f"{split}_iou_0"] == pytest.approx(2 / 3)
        assert scores[f"{split}_iou_1"] == pytest.approx(2 / 3)

    expected = torch.tensor([[[[2.0, 1.0, 0.0]] * 2, [[0.0, 2.0, 4.0]] * 2]])
    target = torch.tensor([[[0, 1, 1], [0, 0, 255]]])
    assert val["val_loss"] == pytest.approx(module.criterion(expected, target).item())


def test_evaluation_refuses_missing_chips(tmp_path):
    data, module = build_evaluation(tmp_path)
    trainer = Trainer(
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        limit_test_batches=1,
    )
    with pytest.raises(ValueError, match="missing 1 of 2 chips"):
        trainer.test(module, datamodule=data, verbose=False)


def test_retry_after_an_interrupted_source_starts_with_empty_metrics(
    tmp_path, monkeypatch
):
    data, module = build_evaluation(tmp_path)
    trainer = Trainer(
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )

    # The first two chips already contributed a score when the third fails.
    def repeat_after_completion():
        return DataLoader(data.test_dataset, sampler=[0, 1, 0])

    with monkeypatch.context() as patch:
        patch.setattr(data, "test_dataloader", repeat_after_completion)
        with pytest.raises(ValueError, match="chip 0 twice"):
            trainer.test(module, datamodule=data, verbose=False)

    (tmp_path / "tiles.csv").write_text(
        "image,target,split\nimage.tif,ignored.tif,test\n"
    )
    with pytest.raises(ValueError, match="no labelled target pixels"):
        trainer.test(module, datamodule=data, verbose=False)


def test_evaluation_with_no_labelled_targets_cannot_report_a_score(tmp_path):
    data, module = build_evaluation(tmp_path, unlabelled=True)
    trainer = Trainer(
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    with pytest.raises(ValueError, match="no labelled target pixels"):
        trainer.test(module, datamodule=data, verbose=False)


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
