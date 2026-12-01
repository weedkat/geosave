from __future__ import annotations

from functools import partial

import torch
from lightning.pytorch import Trainer
from torch import nn
from torch.utils.data import DataLoader, Dataset

import geosave.ml.torch.tasks.classification.supervised as supervised
from tests.ml.torch.tasks.classification.supervised.test_datamodule import (
    FLIP,
    build_data,
)
from tests.ml.torch.tasks.classification.supervised.test_datamodule import (
    Chips as Classes,
)


class Classifier(nn.Module):
    """Average each band over the chip and project the averages to classes."""

    returns = ("logits",)

    def __init__(self, num_classes: int, bands: int = 2) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.projection = nn.Linear(bands, num_classes)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.projection(image.mean(dim=(-2, -1)))


STAGES = {
    "model": {"class_path": f"{__name__}.Classifier", "init_args": {"num_classes": 3}}
}


def build_module(**changes) -> supervised.Module:
    """Return a Module with every argument stated, as the YAML config states it."""
    arguments = {
        "model_chain": STAGES,
        "criterion": nn.CrossEntropyLoss(),
        "optimizer": partial(torch.optim.AdamW, lr=1e-3),
        "param_groups": None,
        "lr_scheduler": None,
        "lr_scheduler_config": None,
        "metrics": ["accuracy_macro"],
    }
    arguments.update(changes)
    return supervised.Module(**arguments)


class _Chips(Dataset):
    def __len__(self) -> int:
        return 6

    def __getitem__(self, index: int):
        image = torch.full((2, 4, 4), float(index % 3))
        return {
            "inputs": {"image": image},
            "target": torch.tensor(index % 3),
        }


def test_lightning_fits_validates_and_tests(tmp_path) -> None:
    module = build_module()
    trainer = Trainer(
        accelerator="cpu",
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        limit_test_batches=1,
        num_sanity_val_steps=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
    )
    loader = DataLoader(_Chips(), batch_size=3)

    trainer.fit(module, train_dataloaders=loader, val_dataloaders=loader)
    fitted = set(trainer.callback_metrics)
    result = trainer.test(module, dataloaders=loader, verbose=False)

    assert {"train_loss", "val_loss", "val_accuracy_macro"} <= fitted
    assert 0.0 <= result[0]["test_accuracy_macro"] <= 1.0


def test_trainer_consumes_model_ready_samples(tmp_path):
    data = build_data(train=Classes(), val=Classes(), augmentations=FLIP, batch_size=2)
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
    assert set(Classes()[0]) == {"inputs", "target"}
