"""Reconstruction loss and encoder transfer from a pretraining module."""

import numpy as np
import pytest
import torch
from lightning.pytorch.cli import LightningCLI
from odc.geo.geobox import GeoBox
from tensordict import TensorDictBase
from tensordict.nn import dispatch

import geosave as gs
from geosave.ml import AutoPipeline
from geosave.ml.torch import Model, Module
from geosave.ml.torch.tasks.pretraining.mim import MIMModule
from geosave.ml.torch.tasks.segmentation.supervised import (
    SemSegModule,
)
from tests.conftest import build_dataset


class Reconstructor(Module):
    in_keys = ["image"]
    out_keys = ["estimates"]

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        image = tensordict[self.in_keys[0]]
        tensordict[self.out_keys[0]] = image
        return tensordict


def test_only_hidden_pixels_contribute_to_absolute_error_and_gradients():
    module = MIMModule(
        Model({"model": Reconstructor()}),
        variables=["red"],
    )
    estimates = torch.tensor([[[[100.0, 0.0, 3.0, 100.0]]]], requires_grad=True)
    target = torch.tensor([[[[0.0, 2.0, 0.0, 1.0]]]])
    hidden = torch.tensor([[[[False, True, True, False]]]])

    loss = module.training_step(({"image": estimates}, {}, target, hidden), 0)

    assert loss.item() == pytest.approx(2.5)
    loss.backward()
    torch.testing.assert_close(
        estimates.grad, torch.tensor([[[[0.0, -0.5, 0.5, 0.0]]]])
    )


def test_cli_builds_an_encoder_that_transfers_to_segmentation(tmp_path):
    grid = GeoBox.from_bbox((0, 0, 480, 320), crs="EPSG:32633", resolution=10)
    red = np.linspace(0, 1, 32 * 48, dtype="float32").reshape(32, 48)
    image = build_dataset(
        {"nir": (("y", "x"), 1 - red), "red": (("y", "x"), red)}, grid
    )
    image.gs.to_cog(tmp_path / "image.tif")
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
                "init_args": {
                    "model": {
                        "class_path": "geosave.create_torch_model",
                        "init_args": {
                            "task": "regression",
                            "out_channels": len(variables),
                            **model,
                        },
                    },
                    "variables": variables,
                },
            },
            "data": {
                "class_path": f"{method}.MIMDataModule",
                "init_args": {
                    "table": str(table),
                    "raster_columns": ["image"],
                    "variables": variables,
                    "preprocessing": [
                        {
                            "class_path": "geosave.ml.SelectBands",
                            "init_args": {"targets": ["image"], "bands": variables},
                        }
                    ],
                    "chip_size": 32,
                    "chip_overlap": 8,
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
    weight = next(cli.model.model["encoder"].parameters())
    module = cli.model
    data = cli.datamodule
    with pytest.raises(NotImplementedError, match="MIMDataModule"):
        AutoPipeline.from_training(module, data)  # type: ignore[arg-type]

    network = gs.create_torch_model("segmentation", **model, num_classes=3)
    segmenter = SemSegModule(network, num_classes=3, nodata=255)
    encoder = segmenter.model["encoder"]
    encoder.load_state_dict(module.model["encoder"].state_dict())
    torch.testing.assert_close(next(encoder.parameters()), weight)
    assert segmenter.eval()(image=torch.ones(1, 2, 32, 32)).shape == (1, 3, 32, 32)
