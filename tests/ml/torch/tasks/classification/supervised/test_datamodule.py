"""Classification augments imagery and keeps each sample's class and context."""

from types import SimpleNamespace

import kornia.augmentation as K
import pytest
import torch

from geosave.ml.torch.tasks.classification.supervised import ClassificationDataModule
from tests.ml.torch.tasks.conftest import image_batch


def test_augmentation_flips_both_sensors_and_preserves_class_ids():
    data = ClassificationDataModule(
        "samples.csv",
        raster_columns=["s1", "s2"],
        class_map={0: "forest", 1: "cropland"},
        batch_size=2,
        augmentations=[K.RandomHorizontalFlip(p=1.0)],
    )
    data.trainer = SimpleNamespace(training=True)  # type: ignore[assignment]
    image = torch.arange(24.0).reshape(2, 1, 3, 4)
    inputs = image_batch(s1=image, s2=image + 1)
    target = torch.tensor([1, 0])

    images, classes = data.on_after_batch_transfer((inputs, target), 0)

    torch.testing.assert_close(images["s1"].tensor, image.flip(-1))
    torch.testing.assert_close(images["s2"].tensor, (image + 1).flip(-1))
    torch.testing.assert_close(images["s1"].transform, inputs["s1"].transform)
    torch.testing.assert_close(classes, target)


def test_class_count_must_match_the_legend_before_opening_the_table():
    data = ClassificationDataModule(
        "samples.csv",
        raster_columns=["image"],
        class_map={0: "forest", 1: "cropland"},
        batch_size=2,
    )
    module = SimpleNamespace(num_classes=3)
    data.trainer = SimpleNamespace(lightning_module=module)  # type: ignore[assignment]

    with pytest.raises(ValueError, match="num_classes"):
        data.setup("fit")
