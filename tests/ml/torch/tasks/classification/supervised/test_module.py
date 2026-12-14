"""Train on class IDs from a table and restore a standalone classification release."""

import json

import geopandas as gpd
import numpy as np
import pytest
import torch
from geopandas.testing import assert_geodataframe_equal
from lightning.pytorch.cli import LightningCLI
from odc.geo.geobox import GeoBox

import geosave as gs
from geosave.ml import Pipeline, PipelineData
from geosave.ml.torch.tasks.classification.supervised import (
    ClassificationDataModule,
    ClassificationModule,
    EncoderConfig,
)
from tests.conftest import build_dataset


def test_loss_and_accuracy_use_one_class_per_sample():
    module = ClassificationModule(
        EncoderConfig(
            "small_cnn", in_channels=1, input_size=32, encoder_args={"width": 4}
        ),
        num_classes=2,
        metrics=["accuracy_micro"],
    )
    image = torch.rand(3, 1, 32, 32)
    target = torch.tensor([1, 0, 0])

    logits = module(image=image)
    assert logits.shape == (3, 2)
    loss = module.training_step(({"image": image}, {}, target), 0)

    torch.testing.assert_close(loss, torch.nn.functional.cross_entropy(logits, target))
    accuracy = (logits.argmax(dim=1) == target).float().mean()
    assert module.train_metrics.compute()["train_accuracy_micro"] == pytest.approx(
        accuracy.item()
    )


def test_cli_fit_test_and_release_keep_the_preparation_and_legend(tmp_path):
    grid = GeoBox.from_bbox((0, 0, 320, 320), crs="EPSG:32633", resolution=10)
    red = np.linspace(0, 1, 32 * 32, dtype="float32").reshape(32, 32)
    rows = ["image,cover,split"]
    for split in ("train", "val", "test"):
        for class_id in (0, 1):
            path = tmp_path / f"{split}-{class_id}.tif"
            nir = red + class_id
            image = build_dataset(
                {"red": (("y", "x"), red), "nir": (("y", "x"), nir)}, grid
            )
            gs.io.write_cog(image, path)
            rows.append(f"{path.name},{class_id},{split}")

    table = tmp_path / "samples.csv"
    table.write_text("\n".join(rows))
    method = "geosave.ml.torch.tasks.classification.supervised"
    class_map = {0: "forest", 1: "cropland"}
    cli = LightningCLI(
        subclass_mode_model=True,
        subclass_mode_data=True,
        auto_configure_optimizers=False,
        save_config_callback=None,
        seed_everything_default=0,
        run=False,
        args={
            "model": {
                "class_path": f"{method}.ClassificationModule",
                "init_args": {
                    "model": {
                        "encoder": "small_cnn",
                        "in_channels": 2,
                        "input_size": 32,
                        "encoder_args": {"width": 4},
                    },
                    "num_classes": 2,
                },
            },
            "data": {
                "class_path": f"{method}.ClassificationDataModule",
                "init_args": {
                    "table": str(table),
                    "raster_columns": ["image"],
                    "target_column": "cover",
                    "class_map": class_map,
                    "preprocessing_steps": [
                        {
                            "class_path": "geosave.ml.SelectBands",
                            "init_args": {
                                "bands": ["nir", "red"],
                                "targets": ["image"],
                            },
                        },
                        {
                            "class_path": "geosave.ml.MaskAndScale",
                            "init_args": {"targets": ["image"]},
                        },
                    ],
                    "batch_size": 2,
                },
            },
            "trainer": {
                "accelerator": "cpu",
                "max_epochs": 1,
                "logger": False,
                "enable_progress_bar": False,
                "enable_model_summary": False,
                "enable_checkpointing": False,
                "default_root_dir": str(tmp_path),
            },
        },
    )

    cli.trainer.fit(cli.model, datamodule=cli.datamodule)
    assert cli.trainer.global_step == 1
    for name in ("train_loss", "val_loss", "val_accuracy_micro", "val_f1_macro"):
        assert torch.isfinite(cli.trainer.callback_metrics[name])

    checkpoint = tmp_path / "classifier.ckpt"
    cli.trainer.save_checkpoint(checkpoint)
    (scores,) = cli.trainer.test(cli.model, datamodule=cli.datamodule, verbose=False)
    pixels, context, targets = next(iter(cli.datamodule.test_dataloader()))
    assert targets.tolist() == [0, 1]
    np.testing.assert_allclose(pixels["image"][1, 0], red + 1)
    np.testing.assert_allclose(pixels["image"][1, 1], red)

    table.rename(tmp_path / "archived.csv")
    module = ClassificationModule.load_from_checkpoint(
        checkpoint, weights_only=False
    ).eval()
    data = ClassificationDataModule.load_from_checkpoint(checkpoint, weights_only=False)
    with torch.inference_mode():
        logits = module(**pixels, **context)
        confidence, classes = logits.softmax(dim=1).max(dim=1)
    assert scores["test_accuracy_micro"] == pytest.approx(
        (classes == targets).float().mean().item()
    )

    pipeline = data.create_pipeline(module.model)
    release = tmp_path / "classifier"
    pipeline.save_pretrained(release)
    config = json.loads((release / "config.json").read_text())
    assert (
        config["predictor"]["class_path"] == "geosave.ml.torch.ClassificationPredictor"
    )

    loaded = Pipeline.from_pretrained(release, local_files_only=True)
    sample = PipelineData({"image": gs.open_raster(tmp_path / "test-1.tif")})
    prediction = loaded(sample, device="cpu").prediction
    expected = pipeline(sample, device="cpu").prediction
    assert isinstance(prediction, gpd.GeoDataFrame)
    assert isinstance(expected, gpd.GeoDataFrame)
    assert_geodataframe_equal(prediction, expected)
    assert prediction.class_id.item() == classes[1].item()
    assert prediction.class_name.item() == class_map[classes[1].item()]
    assert prediction.geometry.iloc[0].equals(grid.extent.geom)
    assert prediction.confidence.item() == pytest.approx(confidence[1].item())
