"""Labelled and unlabelled training inputs share the supervised release pipeline."""

from types import SimpleNamespace

import kornia.augmentation as K
import numpy as np
import pytest
import torch
from lightning.pytorch.cli import LightningCLI
from odc.geo.geobox import GeoBox

import geosave as gs
from geosave.ml import AutoPipeline
from geosave.ml.torch.tasks.segmentation.fixmatch import SemSegDataModule, SemSegModule
from tests.conftest import build_dataset
from tests.ml.torch.tasks.segmentation.supervised.test_datamodule import (
    FLIP,
    build_batch,
)
from tests.ml.torch.tasks.segmentation.supervised.test_module import (
    CHAIN_ARGS,
    write_tiles,
)


def build_data(strong_augmentations):
    return SemSegDataModule(
        "labels.csv",
        unlabeled_table="images.csv",
        raster_columns=["image"],
        nodata=255,
        class_map={0: "background", 1: "target"},
        chip_size=8,
        batch_size=2,
        augmentations=FLIP,
        strong_augmentations=strong_augmentations,
    )


def test_views_share_the_same_pixels_and_context_before_adding_noise():
    data = build_data([K.RandomGaussianNoise(std=0.1, p=1.0)])
    data.trainer = SimpleNamespace(training=True)  # type: ignore[assignment]
    pixels, context, target = build_batch()
    image = pixels["image"]
    sensors = {"s1": image, "s2": image + 10}
    batch = {
        "labeled": (pixels, context, target),
        "unlabeled": (sensors, context),
    }

    result = data.on_after_batch_transfer(batch, 0)
    labeled, _, labels = result["labeled"]
    torch.testing.assert_close(labeled["image"], image.flip(-1))
    torch.testing.assert_close(labels, target.flip(-1))

    weak = result["unlabeled"]["weak"]
    strong = result["unlabeled"]["strong"]
    for name, sensor in sensors.items():
        torch.testing.assert_close(weak[name], sensor.flip(-1))
        assert not torch.equal(strong[name], weak[name])
        torch.testing.assert_close(strong[name], weak[name], atol=1.0, rtol=0.0)
    for name, value in context.items():
        assert weak[name] is value
        assert strong[name] is value


def test_strong_augmentation_must_preserve_geometry():
    with pytest.raises(ValueError, match="geometry"):
        build_data([K.AugmentationSequential(*FLIP)])


def test_fit_uses_an_imagery_only_table_and_releases_a_segmentation_pipeline(tmp_path):
    table = write_tiles(tmp_path)
    extra = tmp_path / "extra"
    extra.mkdir()
    grid = GeoBox.from_bbox((0, 0, 480, 320), crs="EPSG:32633", resolution=10)
    scene = build_dataset(
        {
            "B04": (("y", "x"), np.full((32, 48), 2000, dtype="uint16")),
            "B08": (("y", "x"), np.full((32, 48), 6000, dtype="uint16")),
        },
        grid,
    )
    for band in scene.data_vars.values():
        band.attrs["scale_factor"] = np.float32(0.0001)
    scene.gs.to_cog(extra / "unlabeled.tif")
    images = extra / "images.csv"
    images.write_text("image\nunlabeled.tif\nunlabeled.tif\n")

    method = "geosave.ml.torch.tasks.segmentation.fixmatch"
    cli = LightningCLI(
        subclass_mode_model=True,
        subclass_mode_data=True,
        auto_configure_optimizers=False,
        save_config_callback=None,
        run=False,
        seed_everything_default=0,
        args={
            "model": {
                "class_path": f"{method}.SemSegModule",
                "init_args": {
                    **CHAIN_ARGS,
                    "num_classes": 2,
                    "nodata": 255,
                    "confidence": 0.6,
                    "unlabeled_weight": 0.5,
                },
            },
            "data": {
                "class_path": f"{method}.SemSegDataModule",
                "init_args": {
                    "table": table,
                    "unlabeled_table": str(images),
                    "raster_columns": ["image"],
                    "nodata": 255,
                    "class_map": {0: "low", 1: "high"},
                    "chip_size": 32,
                    "chip_overlap": 8,
                    "batch_size": 2,
                    "preprocessing": [
                        {
                            "class_path": "geosave.ml.SelectBands",
                            "init_args": {
                                "bands": ["B04", "B08"],
                                "targets": ["image"],
                            },
                        },
                        {
                            "class_path": "geosave.ml.MaskAndScale",
                            "init_args": {"targets": ["image"]},
                        },
                        {
                            "class_path": "geosave.ml.Stack",
                            "init_args": {
                                "output": "image",
                                "inputs": ["image"],
                                "dtype": "float32",
                            },
                        },
                    ],
                    "strong_augmentations": [
                        {
                            "class_path": "kornia.augmentation.RandomGaussianNoise",
                            "init_args": {"std": 0.1, "p": 1.0},
                        }
                    ],
                },
            },
            "trainer": {
                "accelerator": "cpu",
                "max_epochs": 1,
                "limit_train_batches": 1,
                "num_sanity_val_steps": 0,
                "logger": False,
                "enable_progress_bar": False,
                "enable_model_summary": False,
                "enable_checkpointing": False,
                "default_root_dir": str(tmp_path),
            },
        },
    )
    cli.trainer.fit(cli.model, cli.datamodule)
    pixels, _ = cli.datamodule.unlabeled_dataset[0]
    torch.testing.assert_close(pixels["image"][:, 0, 0], torch.tensor([0.2, 0.6]))

    metrics = cli.trainer.callback_metrics
    assert torch.isfinite(metrics["val_iou_macro"])
    torch.testing.assert_close(
        metrics["train_loss_step"],
        metrics["train_labeled_loss"] + 0.5 * metrics["train_unlabeled_loss"],
    )

    checkpoint = tmp_path / "fixmatch.ckpt"
    cli.trainer.save_checkpoint(checkpoint)
    images.rename(extra / "archived.csv")
    module = SemSegModule.load_from_checkpoint(checkpoint, weights_only=False)
    data = SemSegDataModule.load_from_checkpoint(checkpoint, weights_only=False)
    assert module.confidence == 0.6
    assert module.unlabeled_weight == 0.5
    assert data.unlabeled_table == str(images)

    (scores,) = cli.trainer.test(module, datamodule=data, verbose=False)
    assert 0 <= scores["test_iou_macro"] <= 1

    release = tmp_path / "release"
    AutoPipeline.from_training(module, data).save_pretrained(release)
    pipeline = AutoPipeline.from_pretrained(release, local_files_only=True)
    scene = gs.open_raster(tmp_path / "image3.tif")
    prediction = pipeline(rasters={"image": scene}, device="cpu").class_ids
    assert prediction is not None
    assert prediction.gs.geobox == scene.gs.geobox
    assert prediction.gs.flags.class_map == {0: "low", 1: "high"}
