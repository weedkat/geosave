"""Reconstruction loss, checkpoint transfer and an unmasked release."""

import numpy as np
import pytest
import torch
import xarray as xr
from lightning.pytorch.cli import LightningCLI
from odc.geo.geobox import GeoBox
from torch import nn

import geosave as gs
from geosave.ml import Pipeline, PipelineData
from geosave.ml.torch import ModelChain
from geosave.ml.torch.tasks.pretraining.mim import MIMDataModule, MIMModule
from geosave.ml.torch.tasks.segmentation.supervised import (
    EncoderDecoderConfig,
    SemSegModule,
)
from geosave.ml.torch.typing import Image
from tests.conftest import build_dataset


class Reconstructor(nn.Module):
    outputs = ("estimates",)

    def forward(self, image: Image) -> torch.Tensor:
        return image


def test_only_hidden_pixels_contribute_to_absolute_error_and_gradients():
    module = MIMModule(ModelChain(head=Reconstructor()), variables=["red"])
    estimates = torch.tensor([[[[100.0, 0.0, 3.0, 100.0]]]], requires_grad=True)
    target = torch.tensor([[[[0.0, 2.0, 0.0, 1.0]]]])
    hidden = torch.tensor([[[[False, True, True, False]]]])

    loss = module.training_step(({"image": estimates}, {}, target, hidden), 0)

    assert loss.item() == pytest.approx(2.5)
    loss.backward()
    torch.testing.assert_close(
        estimates.grad, torch.tensor([[[[0.0, -0.5, 0.5, 0.0]]]])
    )


def test_cli_pretrains_on_images_and_transfers_encoder_to_segmentation(tmp_path):
    grid = GeoBox.from_bbox((0, 0, 480, 320), crs="EPSG:32633", resolution=10)
    red = np.linspace(0, 1, 32 * 48, dtype="float32").reshape(32, 48)
    image = build_dataset(
        {"nir": (("y", "x"), 1 - red), "red": (("y", "x"), red)}, grid
    )
    gs.io.write_cog(image, tmp_path / "image.tif")
    table = tmp_path / "images.csv"
    table.write_text("image,split\nimage.tif,train\nimage.tif,val\nimage.tif,test\n")

    method = "geosave.ml.torch.tasks.pretraining.mim"
    variables = ["red", "nir"]
    model = {
        "encoder": "small_cnn",
        "decoder": "unet",
        "in_channels": 2,
        "input_size": 32,
        "encoder_args": {"width": 4},
        "decoder_args": {"decoder_channels": [16, 8, 4, 4]},
    }
    cli = LightningCLI(
        subclass_mode_model=True,
        subclass_mode_data=True,
        auto_configure_optimizers=False,
        save_config_callback=None,
        seed_everything_default=0,
        run=False,
        args={
            "model": {
                "class_path": f"{method}.MIMModule",
                "init_args": {"model": model, "variables": variables},
            },
            "data": {
                "class_path": f"{method}.MIMDataModule",
                "init_args": {
                    "table": str(table),
                    "raster_columns": ["image"],
                    "variables": variables,
                    "preprocessing_steps": [
                        {
                            "class_path": "geosave.ml.SelectBands",
                            "init_args": {"targets": ["image"], "bands": variables},
                        }
                    ],
                    "chipping": {"size": 32, "overlap": 8},
                    "patch_size": 8,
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
    weight = next(cli.model.model.get_submodule("encoder").parameters())
    before = weight.detach().clone()
    cli.trainer.fit(cli.model, datamodule=cli.datamodule)

    assert cli.trainer.global_step == 1
    assert not torch.equal(before, weight)
    assert torch.isfinite(cli.trainer.callback_metrics["train_loss"])
    val_loss = cli.trainer.callback_metrics["val_loss"].item()
    result = cli.trainer.test(cli.model, datamodule=cli.datamodule, verbose=False)
    assert result[0]["test_loss"] == pytest.approx(val_loss)
    pixels, _, _ = cli.datamodule.train_dataset[0]
    np.testing.assert_allclose(pixels["image"][0], red[:, :32])

    checkpoint = tmp_path / "mim.ckpt"
    cli.trainer.save_checkpoint(checkpoint)
    table.rename(tmp_path / "archived.csv")
    module = MIMModule.load_from_checkpoint(checkpoint, weights_only=False)
    data = MIMDataModule.load_from_checkpoint(checkpoint, weights_only=False)

    segmenter = SemSegModule(EncoderDecoderConfig(**model), num_classes=3, nodata=255)
    encoder = segmenter.model.get_submodule("encoder")
    encoder.load_state_dict(module.model.get_submodule("encoder").state_dict())
    torch.testing.assert_close(next(encoder.parameters()), weight)
    assert segmenter.eval()(image=torch.ones(1, 2, 32, 32)).shape == (1, 3, 32, 32)

    pipeline = data.create_pipeline(module.model)
    release = tmp_path / "release"
    pipeline.save_pretrained(release)
    restored = Pipeline.from_pretrained(release, local_files_only=True)
    inputs = PipelineData({"image": image})
    expected = pipeline(inputs, device="cpu").prediction
    prediction = restored(inputs, device="cpu").prediction
    assert isinstance(prediction, xr.Dataset)
    assert isinstance(expected, xr.Dataset)
    xr.testing.assert_identical(prediction, expected)
    assert list(prediction.data_vars) == variables
    assert prediction.gs.geobox == grid
