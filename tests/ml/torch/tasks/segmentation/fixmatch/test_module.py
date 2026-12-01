from __future__ import annotations

import math
from functools import partial

import pytest
import torch
from lightning.pytorch import Trainer
from torch import nn
from torch.utils.data import DataLoader, Dataset

import geosave.ml.torch.tasks.segmentation.fixmatch as fixmatch
from tests.ml.torch.tasks.segmentation.fixmatch.test_datamodule import (
    Scenes as UnlabeledLabels,
)
from tests.ml.torch.tasks.segmentation.fixmatch.test_datamodule import (
    build_data,
)
from tests.ml.torch.tasks.segmentation.supervised.test_datamodule import (
    FLIP,
)
from tests.ml.torch.tasks.segmentation.supervised.test_datamodule import (
    Chips as Labels,
)

STAGES = {
    "model": {
        "class_path": "tests.ml.torch.tasks.segmentation.supervised.test_module.SegmentationModel",
        "init_args": {"num_classes": 2},
    }
}


def _batch(weak: torch.Tensor, strong: torch.Tensor):
    """Return a training batch with one labeled chip of class 0."""
    image = torch.zeros(1, 2, 4, 4)
    target = torch.zeros(1, 4, 4, dtype=torch.long)
    return {
        "labeled": ({"image": image}, target),
        "unlabeled": {"weak": {"image": weak}, "strong": {"image": strong}},
    }


def build_module(**changes) -> fixmatch.Module:
    """Return a Module with every argument stated, as the YAML config states it."""
    arguments = {
        "model_chain": STAGES,
        "ignore_index": 255,
        "criterion": nn.CrossEntropyLoss(ignore_index=255),
        "optimizer": partial(torch.optim.AdamW, lr=1e-3),
        "param_groups": None,
        "lr_scheduler": None,
        "lr_scheduler_config": None,
        "metrics": ["iou_macro"],
        "chip_size": 4,
        "overlap": 0,
        "mode": "reflect",
        "window": "boxcar",
        "chip_batch_size": 4,
        "context": None,
        "confidence": 0.95,
        "unlabeled_weight": 1.0,
    }
    arguments.update(changes)
    return fixmatch.Module(**arguments)


def _module(**options) -> fixmatch.Module:
    module = build_module(**options)
    module.configure_model()
    return module


def test_unconfident_pseudo_labels_add_no_loss() -> None:
    module = _module()
    weak = torch.zeros(1, 2, 4, 4)
    loss = module.training_step(_batch(weak, torch.randn(1, 2, 4, 4)), 0)

    assert loss.item() == pytest.approx(math.log(2))


def test_confident_pseudo_labels_are_averaged_over_all_pixels() -> None:
    module = _module(unlabeled_weight=2.0)
    weak = torch.zeros(1, 2, 4, 4)
    weak[:, 1, 2:] = 10.0

    loss = module.training_step(_batch(weak, torch.zeros(1, 2, 4, 4)), 0)

    # Labeled: log 2. Eight of sixteen pixels are confident, weighted by 2.
    assert loss.item() == pytest.approx(2 * math.log(2))
    loss.backward()
    assert module.model.get_submodule("model").factor.grad is not None


def test_all_confident_pixels_carry_pseudo_labels() -> None:
    module = _module()
    weak = torch.zeros(1, 2, 4, 4)
    weak[:, 1] = 10.0
    loss = module.training_step(_batch(weak, torch.zeros(1, 2, 4, 4)), 0)

    assert loss.item() == pytest.approx(2 * math.log(2))


class _Batches(Dataset):
    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int):
        image = torch.randn(2, 4, 4)
        return {
            "labeled": ({"image": image}, torch.zeros(4, 4, dtype=torch.long)),
            "unlabeled": {
                "weak": {"image": image},
                "strong": {"image": image + 0.1},
            },
        }


def test_lightning_fits_a_few_steps(tmp_path) -> None:
    module = build_module(confidence=0.5)
    trainer = Trainer(
        accelerator="cpu",
        max_steps=2,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
    )

    trainer.fit(module, train_dataloaders=DataLoader(_Batches(), batch_size=2))

    assert trainer.global_step == 2
    assert {"train_loss", "train_unlabeled_loss", "train_confident"} <= set(
        trainer.callback_metrics
    )


def test_trainer_consumes_model_ready_samples(tmp_path):
    data = build_data(
        train=Labels(),
        val=None,
        unlabeled=UnlabeledLabels(),
        augmentations=FLIP,
        batch_size=2,
    )
    module = build_module()
    trainer = Trainer(
        accelerator="cpu",
        max_steps=1,
        limit_val_batches=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
    )
    trainer.fit(module, datamodule=data)
    assert trainer.global_step == 1
    assert torch.isfinite(trainer.callback_metrics["train_loss"])
