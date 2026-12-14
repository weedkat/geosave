from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import geosave.ml.torch.tasks.segmentation.supervised as supervised
from geosave.geodata.raster.sampling.typing import Chipping, Sampling

FLIP = [{"name": "RandomHorizontalFlip", "init_args": {"p": 1.0}}]


# A 1 m grid that places every test sample.
TRANSFORM = torch.tensor(
    [1.0, 0.0, 500_000.0, 0.0, -1.0, 9_000_000.0], dtype=torch.float64
)
EPSG_CODE = torch.tensor(32749)


def build_data(**changes: object) -> supervised.SemSegDataModule:
    arguments = {
        "table": "tiles.csv",
        "raster_columns": ["image"],
        "target_column": "target",
        "split_column": "split",
        "remap": {0: 0, 1: 1},
        "nodata": 255,
        "class_map": {0: "low", 1: "high"},
        "preprocessing_steps": [],
        "chipping": Chipping(8),
        "sampling": Sampling(),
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
    context = {
        "transform": TRANSFORM.expand(2, 6),
        "epsg_code": EPSG_CODE.expand(2),
        "centroid": torch.tensor([[51.0, 11.0], [51.0, 11.0]]),
    }
    target = torch.arange(2 * chip_size**2).reshape(2, chip_size, chip_size) % 3
    chip_indexes = torch.tensor([0, 1])

    return {"image": image}, context, target, chip_indexes


def test_augmentations_move_image_and_target_together_while_training() -> None:
    data = build_data(augmentations=FLIP)
    # The batched centroid has the same (2, 2) shape as a chip's grid.
    pixels, context, target, chip_indexes = build_batch(chip_size=2)

    moved_pixels, moved_context, moved_target, moved_indexes = (
        data.on_after_batch_transfer((pixels, context, target, chip_indexes), 0)
    )

    torch.testing.assert_close(moved_pixels["image"], pixels["image"].flip(-1))
    assert moved_context is context
    assert torch.equal(moved_target, target.flip(-1))
    assert moved_target.dtype == torch.int64
    assert moved_indexes is chip_indexes


def test_one_labelled_pixel_is_enough_for_a_training_batch():
    data = build_data()
    pixels, context, target, chip_indexes = build_batch()
    target.fill_(data.nodata)
    target[0, 0, 0] = 0

    _, _, result, _ = data.on_after_batch_transfer(
        (pixels, context, target, chip_indexes), 0
    )
    assert torch.equal(result, target)


def test_a_pixel_an_augmentation_invents_is_ignored() -> None:
    translate = [
        {
            "name": "RandomAffine",
            "init_args": {"degrees": 0.0, "translate": [0.5, 0.5], "p": 1.0},
        }
    ]
    data = build_data(augmentations=translate, nodata=9)
    pixels, context, target, chip_indexes = build_batch()

    _, _, moved, _ = data.on_after_batch_transfer(
        (pixels, context, torch.zeros_like(target), chip_indexes), 0
    )

    assert set(moved.unique().tolist()) == {0, 9}
