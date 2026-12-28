"""Score a classification batch and restore a standalone classification release."""

import json

import geopandas as gpd
import numpy as np
import pytest
import torch
from geopandas.testing import assert_geodataframe_equal
from lightning.pytorch.cli import LightningCLI
from odc.geo.geobox import GeoBox

import geosave as gs
from geosave.ml import AutoPipeline, preprocess_rasters
from geosave.ml.torch.tasks.classification.supervised import (
    ClassificationModule,
)
from tests.conftest import build_dataset


def test_loss_and_accuracy_use_one_class_per_sample():
    module = ClassificationModule(
        gs.create_torch_model(
            "classification",
            encoder="small_cnn",
            in_channels=1,
            input_size=32,
            encoder_args={"width": 4},
        ),
        num_classes=2,
        metrics=["accuracy_micro"],
    )
    image = torch.rand(3, 1, 32, 32)
    target = torch.tensor([1, 0, 0])

    logits = module(image=image)
    assert logits.shape == (3, 2)
    loss = module.training_step(({"image": image}, target), 0)

    torch.testing.assert_close(loss, torch.nn.functional.cross_entropy(logits, target))
    accuracy = (logits.argmax(dim=1) == target).float().mean()
    assert module.train_metrics.compute()["train_accuracy_micro"] == pytest.approx(
        accuracy.item()
    )


def test_cli_release_keeps_the_preparation_and_legend(tmp_path):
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
            image.gs.to_cog(path)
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
                        "class_path": "geosave.create_torch_model",
                        "init_args": {
                            "task": "classification",
                            "num_classes": 2,
                            "encoder": "small_cnn",
                            "in_channels": 2,
                            "input_size": 32,
                            "encoder_args": {"width": 4},
                        },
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
                    "preprocessing": [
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

    module = cli.model.eval()
    data = cli.datamodule
    sample = {"image": gs.open_raster(tmp_path / "test-1.tif")}
    image = preprocess_rasters(sample, data.preprocessing)["image"]
    pixels = image.to_dataarray("band").gs.to_tensor().float().tensor
    np.testing.assert_allclose(pixels[0], red + 1)
    np.testing.assert_allclose(pixels[1], red)
    with torch.inference_mode():
        logits = module(image=pixels.unsqueeze(0))
        confidence, classes = logits.softmax(dim=1).max(dim=1)

    pipeline = AutoPipeline.from_training(module, data)
    release = tmp_path / "classifier"
    pipeline.save_pretrained(release)
    config = json.loads((release / "config.json").read_text())
    assert config["class_path"] == "geosave.ml.torch.ClassificationPipeline"

    loaded = AutoPipeline.from_pretrained(release, local_files_only=True)
    prediction = loaded(rasters=sample, device="cpu").classifications
    expected = pipeline(rasters=sample, device="cpu").classifications
    assert isinstance(prediction, gpd.GeoDataFrame)
    assert isinstance(expected, gpd.GeoDataFrame)
    assert_geodataframe_equal(prediction, expected)
    assert prediction.class_id.item() == classes[0].item()
    assert prediction.class_name.item() == class_map[classes[0].item()]
    assert prediction.geometry.iloc[0].equals(grid.extent.geom)
    assert prediction.confidence.item() == pytest.approx(confidence[0].item())
