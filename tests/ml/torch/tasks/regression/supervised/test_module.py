"""Train on finite target entries and release a named estimate for each channel."""

import numpy as np
import pytest
import torch
import xarray as xr
from lightning.pytorch.cli import LightningCLI
from odc.geo.geobox import GeoBox
from tensordict import TensorDictBase
from tensordict.nn import dispatch
from torch import nn

from geosave.ml import AutoPipeline, RegressionOutput
from geosave.ml.torch import Model, Module
from geosave.ml.torch.tasks.regression.supervised import (
    RegressionDataModule,
    RegressionModule,
)
from tests.conftest import build_dataset


class Scale(Module):
    in_keys = ["image"]
    out_keys = ["estimates"]

    def __init__(self):
        super().__init__()
        self.factor = nn.Parameter(torch.tensor(1.0))

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        image = tensordict[self.in_keys[0]]
        tensordict[self.out_keys[0]] = image * self.factor
        return tensordict


def test_measurements_are_selected_independently_for_each_variable():
    scale = Scale()
    model = Model({"model": scale})
    module = RegressionModule(model, variables=["low", "high"])
    image = torch.tensor([[[[1.0, 8.0]], [[2.0, 3.0]]]])
    target = torch.tensor([[[[0.0, torch.nan]], [[torch.inf, 1.0]]]])

    loss = module.training_step(({"image": image}, {}, target), 0)

    # Only 1 vs 0 and 3 vs 1 are measured.
    assert loss.item() == pytest.approx(2.5)
    assert module.train_metrics.compute()["train_mae"].item() == pytest.approx(1.5)
    loss.backward()
    assert scale.factor.grad is not None
    assert scale.factor.grad.item() == pytest.approx(7.0)


def test_cli_fit_checkpoint_and_release_preserve_named_outputs(tmp_path):
    grid = GeoBox.from_bbox((0, 0, 480, 320), crs="EPSG:32633", resolution=10)
    red = np.linspace(0, 1, 32 * 48, dtype="float32").reshape(32, 48)
    nir = 1 - red
    image = build_dataset({"red": (("y", "x"), red), "nir": (("y", "x"), nir)}, grid)
    # The target file stores the variables in the opposite order to the model.
    target = build_dataset(
        {"shoot_mass": (("y", "x"), nir * 3), "root_mass": (("y", "x"), red * 2)},
        grid,
    )
    image.gs.to_cog(tmp_path / "image.tif")
    target.gs.to_cog(tmp_path / "mass.tif")
    table = tmp_path / "measurements.csv"
    table.write_text(
        "image,target,split\nimage.tif,mass.tif,train\nimage.tif,mass.tif,train\nimage.tif,mass.tif,val\n"
    )

    method = "geosave.ml.torch.tasks.regression.supervised"
    variables = ["root_mass", "shoot_mass"]
    cli = LightningCLI(
        subclass_mode_model=True,
        subclass_mode_data=True,
        auto_configure_optimizers=False,
        save_config_callback=None,
        seed_everything_default=0,
        run=False,
        args={
            "model": {
                "class_path": f"{method}.RegressionModule",
                "init_args": {
                    "model": {
                        "class_path": "geosave.create_torch_model",
                        "init_args": {
                            "task": "regression",
                            "out_channels": len(variables),
                            "encoder": "small_cnn",
                            "decoder": "unet",
                            "in_channels": 2,
                            "input_size": 32,
                        },
                    },
                    "variables": variables,
                },
            },
            "data": {
                "class_path": f"{method}.RegressionDataModule",
                "init_args": {
                    "table": str(table),
                    "raster_columns": ["image"],
                    "variables": variables,
                    "units": ["kg", "kg"],
                    "chip_size": 32,
                    "chip_overlap": 8,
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
    for name in (
        "train_loss_step",
        "train_loss_epoch",
        "val_loss",
        "val_mae",
        "val_rmse",
        "val_r2",
    ):
        assert torch.isfinite(cli.trainer.callback_metrics[name])

    pixels, _, measurements = cli.datamodule.train_dataset[0]
    assert len(cli.datamodule.train_dataset) == 2
    np.testing.assert_allclose(measurements[0], pixels["image"][0] * 2)
    np.testing.assert_allclose(measurements[1], pixels["image"][1] * 3)

    checkpoint = tmp_path / "mass.ckpt"
    cli.trainer.save_checkpoint(checkpoint)
    table.rename(tmp_path / "archived.csv")
    module = RegressionModule.load_from_checkpoint(checkpoint, weights_only=False)
    data = RegressionDataModule.load_from_checkpoint(checkpoint, weights_only=False)

    pipeline = AutoPipeline.from_training(module, data)
    release = tmp_path / "release"
    pipeline.save_pretrained(release)
    reloaded = AutoPipeline.from_pretrained(release, local_files_only=True)
    rasters = {"image": image}
    expected = pipeline(rasters=rasters, device="cpu").estimates
    output = reloaded(rasters=rasters, device="cpu")
    assert isinstance(output, RegressionOutput)
    prediction = output.estimates

    assert prediction is not None and expected is not None
    xr.testing.assert_identical(prediction, expected)
    assert list(prediction.data_vars) == variables
    assert prediction.gs.geobox == grid
    for name in variables:
        assert prediction[name].dtype == np.float32
        assert prediction[name].attrs["units"] == "kg"
