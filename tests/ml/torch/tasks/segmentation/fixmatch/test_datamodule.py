from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import Dataset

import geosave.ml.torch.tasks.segmentation.fixmatch as fixmatch
from geosave.ml.torch.tasks.segmentation.supervised import InputSample
from tests.ml.torch.tasks.segmentation.supervised.test_datamodule import (
    FLIP,
    Chips,
    Tiles,
    _batch,
)

NOISE = [{"name": "RandomGaussianNoise", "init_args": {"std": 0.5, "p": 1.0}}]


class Scenes(Dataset[InputSample]):
    """Unlabeled source returning only model inputs."""

    def __len__(self) -> int:
        return 6

    def __getitem__(self, index: int) -> InputSample:
        return {"image": torch.full((2, 8, 8), float(index))}


def test_strong_augmentations_cannot_move_geometry(tmp_path):
    with pytest.raises(ValueError, match="geometry"):
        _training(tmp_path, strong_augmentations=FLIP)


def build_data(**changes: object) -> fixmatch.DataModule:
    """Return a DataModule with every argument stated, as the YAML config states it."""
    arguments = {
        "train": Chips(),
        "val": Tiles(),
        "test": None,
        "unlabeled": Scenes(),
        "layers": ["image"],
        "augmentations": [],
        "strong_augmentations": [],
        "cutmix": 0.0,
        "ignore_index": 255,
        "batch_size": 8,
        "eval_batch_size": 1,
        "num_workers": 0,
    }
    arguments.update(changes)
    return fixmatch.DataModule(**arguments)


def _training(tmp_path: Path, **options: object) -> fixmatch.DataModule:
    """Build only the batch pipelines of a module that is fitting."""
    data = build_data(**options)
    data.trainer = SimpleNamespace(training=True)  # type: ignore[assignment]
    return data


def _unlabeled(times: int = 0) -> InputSample:
    inputs, _ = _batch(times)
    inputs["location_coords"] = torch.ones(2, 2)

    return inputs


def test_strong_views_perturb_the_weak_view_without_moving_it(tmp_path) -> None:
    data = _training(tmp_path, augmentations=FLIP, strong_augmentations=NOISE)
    inputs = _unlabeled()

    batch = data.on_after_batch_transfer(
        {"labeled": _batch(), "unlabeled": _unlabeled()}, 0
    )

    views = batch["unlabeled"]
    weak, strong = views["weak"], views["strong"]
    torch.testing.assert_close(weak["image"], inputs["image"].flip(-1))
    noise = strong["image"] - weak["image"]
    assert noise.abs().gt(0).any()
    assert noise.abs().mean() < 2.0
    assert torch.equal(weak["location_coords"], inputs["location_coords"])
    assert set(views) == {"weak", "strong"}


def test_labeled_chips_are_finished_as_in_supervised_training(tmp_path) -> None:
    data = _training(tmp_path, augmentations=FLIP)
    original = _batch()

    batch = data.on_after_batch_transfer(
        {"labeled": _batch(), "unlabeled": _unlabeled()}, 0
    )

    inputs, target = batch["labeled"]
    original_inputs, original_target = original
    torch.testing.assert_close(inputs["image"], original_inputs["image"].flip(-1))
    assert torch.equal(target, original_target.flip(-1))


def test_shared_geometry_is_applied_before_splitting_views(tmp_path) -> None:
    crop = [{"name": "CenterCrop", "init_args": {"size": (4, 4)}}]
    data = _training(tmp_path, augmentations=crop)
    original = _unlabeled(times=2)

    result = data.on_after_batch_transfer(
        {"labeled": _batch(), "unlabeled": original}, 0
    )

    for view in ("weak", "strong"):
        torch.testing.assert_close(
            result["unlabeled"][view]["image"],
            original["image"][..., 2:6, 2:6],
        )
