from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import Dataset

import geosave.ml.torch.tasks.regression.mean_teacher as mean_teacher
from geosave.ml.torch.tasks.regression.supervised import InputSample
from tests.ml.torch.tasks.regression.supervised.test_datamodule import Chips


FLIP = [{"name": "RandomHorizontalFlip", "init_args": {"p": 1.0}}]


def _batch() -> dict:
    image = torch.arange(2 * 2 * 8 * 8, dtype=torch.float32).reshape(2, 2, 8, 8)
    return {"inputs": {"image": image}}


NOISE = [{"name": "RandomGaussianNoise", "init_args": {"std": 0.5, "p": 1.0}}]


class Scenes(Dataset[InputSample]):
    """Unlabeled source returning only model inputs."""

    def __len__(self) -> int:
        return 6

    def __getitem__(self, index: int) -> InputSample:
        return {"inputs": {"image": torch.full((2, 8, 8), float(index))}}


def test_strong_augmentations_cannot_move_geometry(tmp_path):
    with pytest.raises(ValueError, match="geometry"):
        _training(tmp_path, strong_augmentations=FLIP)


def build_data(**changes: object) -> mean_teacher.DataModule:
    """Return a DataModule with every argument stated, as the YAML config states it."""
    arguments = {
        "train": Chips(),
        "val": Chips(),
        "test": None,
        "unlabeled": Scenes(),
        "layers": ["image"],
        "augmentations": [],
        "strong_augmentations": [],
        "batch_size": 8,
        "num_workers": 0,
    }
    arguments.update(changes)
    return mean_teacher.DataModule(**arguments)


def _training(tmp_path: Path, **options: object) -> mean_teacher.DataModule:
    """Build only the batch pipelines of a module that is fitting."""
    data = build_data(**options)
    data.trainer = SimpleNamespace(training=True)  # type: ignore[assignment]
    return data


def test_labeled_values_and_unlabeled_views_are_finished_together(tmp_path) -> None:
    data = _training(tmp_path, augmentations=FLIP, strong_augmentations=NOISE)
    image = _batch()["inputs"]["image"]
    values = torch.arange(2 * 8 * 8, dtype=torch.float32).reshape(2, 1, 8, 8)
    unlabeled = _batch()

    batch = data.on_after_batch_transfer(
        {
            "labeled": {**_batch(), "target": values},
            "unlabeled": {"inputs": unlabeled["inputs"]},
        },
        0,
    )

    views = batch["unlabeled"]
    assert torch.equal(batch["labeled"]["target"], values.flip(-1))
    torch.testing.assert_close(views["weak"]["image"], image.flip(-1))
    assert (views["strong"]["image"] - views["weak"]["image"]).abs().gt(0).any()
    assert set(views) == {"weak", "strong"}


def test_evaluation_batches_are_supervised_ones(tmp_path) -> None:
    data = _training(tmp_path)
    data.trainer = SimpleNamespace(training=False)  # type: ignore[assignment]
    values = torch.ones(2, 1, 8, 8)

    batch = data.on_after_batch_transfer({**_batch(), "target": values}, 0)

    assert torch.equal(batch["target"], values)
