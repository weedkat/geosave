from __future__ import annotations

from types import SimpleNamespace

import kornia.augmentation as K
import numpy as np
import pytest
import torch
from tensordict import TensorDict

import geosave.ml.torch.tasks.segmentation.supervised as supervised
from geosave.geodata.raster.torch.geotensor import GeoTensor

FLIP = [K.RandomHorizontalFlip(p=1.0)]


def build_data(**changes: object) -> supervised.SemSegDataModule:
    arguments = {
        "table": "tiles.csv",
        "raster_columns": ["image"],
        "target_column": "target",
        "split_column": "split",
        "remap": {0: 0, 1: 1},
        "nodata": 255,
        "class_map": {0: "low", 1: "high"},
        "chip_size": 8,
        "batch_size": 2,
        "num_workers": 0,
        "augmentations": [],
    }
    arguments.update(changes)

    data = supervised.SemSegDataModule(**arguments)
    data.trainer = SimpleNamespace(training=True)  # type: ignore[assignment]

    return data


@pytest.mark.parametrize("remap", [{}, {0: 0, 1: 2}, {0: -1}])
def test_remap_must_assign_known_classes_or_nodata(remap):
    with pytest.raises(ValueError, match="remap"):
        build_data(remap=remap)


@pytest.mark.parametrize(
    ("num_classes", "nodata", "mismatch"), [(3, 255, "num_classes"), (2, 9, "nodata")]
)
def test_the_module_and_data_must_agree_before_opening_the_table(
    num_classes, nodata, mismatch
):
    data = build_data()
    module = SimpleNamespace(num_classes=num_classes, nodata=nodata)
    data.trainer = SimpleNamespace(lightning_module=module)  # type: ignore[assignment]

    with pytest.raises(ValueError, match=mismatch):
        data.setup("fit")


def build_batch(chip_size: int = 8):
    shape = (2, 2, chip_size, chip_size)
    image = torch.arange(float(np.prod(shape))).reshape(shape)
    target = torch.arange(2 * chip_size**2).reshape(2, chip_size, chip_size) % 3

    images = GeoTensor(
        tensor=image,
        transform=torch.eye(3, dtype=torch.float64).expand(2, 3, 3),
        crs=None,
        batch_size=[2],
    )
    return TensorDict(image=images, batch_size=[2]), target


def test_augmentations_move_image_and_target_together_while_training() -> None:
    data = build_data(augmentations=FLIP)
    images, target = build_batch(chip_size=2)

    moved, moved_target = data.on_after_batch_transfer((images, target), 0)

    torch.testing.assert_close(moved["image"].tensor, images["image"].tensor.flip(-1))
    torch.testing.assert_close(moved["image"].transform, images["image"].transform)
    assert torch.equal(moved_target, target.flip(-1))
    assert moved_target.dtype == torch.int64


def test_one_labelled_pixel_is_enough_for_a_training_batch():
    data = build_data()
    images, target = build_batch()
    target.fill_(data.nodata)
    target[0, 0, 0] = 0

    _, result = data.on_after_batch_transfer((images, target), 0)
    assert torch.equal(result, target)


def test_a_pixel_an_augmentation_invents_is_ignored() -> None:
    translate = [K.RandomAffine(degrees=0.0, translate=(0.5, 0.5), p=1.0)]
    data = build_data(augmentations=translate, nodata=9)
    images, target = build_batch()

    _, moved = data.on_after_batch_transfer((images, torch.zeros_like(target)), 0)

    assert set(moved.unique().tolist()) == {0, 9}
