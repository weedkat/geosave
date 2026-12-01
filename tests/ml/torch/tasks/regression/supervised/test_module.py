from __future__ import annotations

from functools import partial

import pytest
import torch
from lightning.pytorch import Trainer
from torch import nn
from torch.utils.data import DataLoader, Dataset

import geosave.ml.torch.tasks.regression.supervised as supervised
from tests.ml.torch.tasks.regression.supervised.test_datamodule import (
    FLIP,
    build_data,
)
from tests.ml.torch.tasks.regression.supervised.test_datamodule import (
    Chips as Values,
)


class Scale(nn.Module):
    """Predict the first band times a learnt factor."""

    returns = ("logits",)

    def __init__(self) -> None:
        super().__init__()
        self.variables = ["biomass"]
        self.factor = nn.Parameter(torch.tensor(1.0))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return image[:, :1] * self.factor


class Unnamed(nn.Module):
    """Predict without naming its variables."""

    returns = ("logits",)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return image


STAGES = {"model": {"class_path": f"{__name__}.Scale"}}


def build_module(**changes) -> supervised.Module:
    """Return a Module with every argument stated, as the YAML config states it."""
    arguments = {
        "model_chain": STAGES,
        "criterion": nn.MSELoss(),
        "optimizer": partial(torch.optim.AdamW, lr=1e-3),
        "param_groups": None,
        "lr_scheduler": None,
        "lr_scheduler_config": None,
        "metrics": ["mae", "rmse", "r2"],
    }
    arguments.update(changes)
    return supervised.Module(**arguments)


def _module() -> supervised.Module:
    module = build_module()
    module.configure_model()
    return module


def test_only_known_pixels_are_scored() -> None:
    module = _module()
    target = torch.tensor([[[[3.0, torch.nan], [1.0, 1.0]]]])
    batch: supervised.Sample = {
        "inputs": {"image": torch.ones(1, 2, 2, 2)},
        "target": target,
    }

    loss = module.training_step(batch, 0)

    # Errors 2, 0, 0 over the three known pixels.
    assert loss.item() == pytest.approx(4 / 3)


def test_unknown_targets_produce_zero_loss_and_no_metric_update() -> None:
    module = _module()
    batch = {
        "inputs": {"image": torch.ones(1, 2, 2, 2)},
        "target": torch.full((1, 1, 2, 2), torch.nan),
    }

    loss = module.training_step(batch, 0)
    loss.backward()

    assert loss.item() == 0.0
    assert module.model.get_submodule("model").factor.grad.item() == 0.0
    assert module.train_metrics["train_mae"].update_count == 0


def test_evaluation_scores_all_known_targets() -> None:
    module = _module()
    batch: supervised.Sample = {
        "inputs": {"image": torch.ones(1, 2, 2, 2)},
        "target": torch.tensor([[[[3.0, torch.nan], [5.0, 1.0]]]]),
    }

    predictions, target = module._evaluate(batch)

    assert target.tolist() == [3.0, 5.0, 1.0]
    assert predictions.tolist() == [1.0, 1.0, 1.0]


class _Chips(Dataset):
    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int):
        image = torch.rand(2, 4, 4)
        return {
            "inputs": {"image": image},
            "target": image[:1] * 2,
        }


def test_lightning_fits(tmp_path) -> None:
    module = build_module(optimizer=partial(torch.optim.SGD, lr=0.5))
    trainer = Trainer(
        accelerator="cpu",
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        num_sanity_val_steps=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
    )

    loader = DataLoader(_Chips(), batch_size=2)
    trainer.fit(module, train_dataloaders=loader, val_dataloaders=loader)

    assert {"train_loss", "train_mae", "val_loss", "val_rmse"} <= set(
        trainer.callback_metrics
    )
    assert module.model.get_submodule("model").factor.item() > 1.0


class EndToEnd(nn.Module):
    """An end-to-end regressor with its own layers."""

    returns = ("logits",)

    def __init__(self) -> None:
        super().__init__()
        self.variables = ["biomass"]
        self.layer = nn.Conv2d(2, 1, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.layer(image)


def test_lightning_fits_an_end_to_end_model(tmp_path) -> None:
    module = build_module(model_chain={"model": {"class_path": f"{__name__}.EndToEnd"}})
    trainer = Trainer(
        accelerator="cpu",
        fast_dev_run=True,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
    )

    trainer.fit(module, train_dataloaders=DataLoader(_Chips(), batch_size=2))

    assert module.variables == ["biomass"]
    assert "train_loss" in trainer.callback_metrics


def test_trainer_consumes_model_ready_samples(tmp_path):
    data = build_data(train=Values(), val=Values(), augmentations=FLIP, batch_size=2)
    module = build_module()
    trainer = Trainer(
        accelerator="cpu",
        fast_dev_run=True,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
    )
    trainer.fit(module, datamodule=data)
    assert trainer.global_step == 1
    assert torch.isfinite(trainer.callback_metrics["train_loss"])
    assert set(Values()[0]) == {"inputs", "target"}
