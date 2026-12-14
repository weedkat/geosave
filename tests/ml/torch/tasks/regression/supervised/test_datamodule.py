"""Regression augmentation respects measured values and missing pixels."""

from types import SimpleNamespace

import pytest
import torch

import geosave as gs
from geosave.ml.torch.tasks.regression.supervised import RegressionDataModule


def build_data(augmentations=None):
    data = RegressionDataModule(
        "measurements.csv",
        raster_columns=["image"],
        variables=["low", "high"],
        units=["m", "m"],
        chipping=gs.Chipping(4),
        batch_size=1,
        augmentations=augmentations,
    )
    data.trainer = SimpleNamespace(training=True)  # type: ignore[assignment]
    return data


def test_model_and_target_variable_order_must_agree_before_setup():
    data = build_data()
    module = SimpleNamespace(variables=["high", "low"])
    data.trainer = SimpleNamespace(lightning_module=module)  # type: ignore[assignment]

    with pytest.raises(ValueError, match="same order"):
        data.setup("fit")


def test_augmentation_moves_measurements_and_missing_pixels_with_inputs():
    data = build_data([{"name": "RandomHorizontalFlip", "init_args": {"p": 1.0}}])
    image = torch.arange(16.0).reshape(1, 1, 4, 4)
    target = torch.cat((image - 1, image + 2), dim=1)
    target[0, 0, 2, 1] = torch.nan
    context = {"centroid": torch.tensor([[2.0, 100.0]])}
    batch = ({"image": image}, context, target, torch.tensor([3]))

    pixels, moved_context, measurements, _ = data.on_after_batch_transfer(batch, 0)

    torch.testing.assert_close(pixels["image"], image.flip(-1))
    torch.testing.assert_close(measurements, target.flip(-1), equal_nan=True)
    assert moved_context is context


def test_rotation_preserves_measured_zeros_and_leaves_new_corners_missing():
    data = build_data(
        [{"name": "RandomRotation", "init_args": {"degrees": (45, 45), "p": 1.0}}]
    )
    image = torch.ones(1, 1, 4, 4)
    target = torch.zeros(1, 2, 4, 4)
    batch = ({"image": image}, {}, target, torch.tensor([0]))

    _, _, measurements, _ = data.on_after_batch_transfer(batch, 0)

    assert measurements[:, :, 0, 0].isnan().all()
    assert (measurements[:, :, 1:3, 1:3] == 0).all()


def test_a_training_batch_without_any_measurement_is_a_data_error():
    data = build_data()
    batch = (
        {"image": torch.zeros(1, 1, 4, 4)},
        {},
        torch.full((1, 2, 4, 4), torch.nan),
        torch.tensor([3]),
    )

    with pytest.raises(ValueError, match="no finite target"):
        data.on_after_batch_transfer(batch, 0)
