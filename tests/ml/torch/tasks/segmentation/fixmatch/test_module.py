"""FixMatch learns from labelled pixels and confident weak-view predictions."""

import math

import pytest
import torch
from torch import nn

from geosave.geodata.raster.context.typing import Centroid
from geosave.ml.torch import ModelChain
from geosave.ml.torch.tasks.segmentation.fixmatch import SemSegModule
from geosave.ml.torch.typing import Image


class PixelClassifier(nn.Module):
    outputs = ("logits",)

    def forward(self, image: Image, centroid: Centroid[torch.Tensor]) -> torch.Tensor:
        score = image[:, 0] - centroid[:, 0, None, None]
        return torch.stack((torch.zeros_like(score), score), dim=1)


@pytest.fixture
def module():
    model = ModelChain(classifier=PixelClassifier())
    return SemSegModule(
        model, num_classes=2, nodata=255, confidence=0.95, unlabeled_weight=2.0
    )


def build_batch(weak, strong):
    pixels = {"image": torch.ones(1, 1, 1, 2)}
    context = {"centroid": torch.tensor([[1.0, 0.0]])}
    target = torch.tensor([[[0, 255]]])
    centroid = torch.zeros(1, 2)

    return {
        "labeled": (pixels, context, target, torch.tensor([0])),
        "unlabeled": {
            "weak": {"image": weak, "centroid": centroid},
            "strong": {"image": strong, "centroid": centroid},
        },
    }


def test_confident_pixels_contribute_to_the_mean_over_all_unlabelled_pixels(module):
    weak = torch.tensor([[[[5.0, 2.0]]]], requires_grad=True)
    strong = torch.zeros_like(weak, requires_grad=True)

    loss = module.training_step(build_batch(weak, strong), 0)

    # Only the first weak pixel clears 0.95. Its strong view predicts class 0.
    assert loss.item() == pytest.approx(math.log(2) + 2 * math.log(2) / 2)
    loss.backward()
    assert weak.grad is None
    torch.testing.assert_close(strong.grad, torch.tensor([[[[-0.5, 0.0]]]]))
    assert module.train_metrics.compute()["train_accuracy_micro"].item() == 1.0


def test_no_confident_pixels_leaves_only_the_labelled_loss(module):
    weak = torch.zeros(1, 1, 1, 2)
    strong = torch.full_like(weak, 5.0)

    loss = module.training_step(build_batch(weak, strong), 0)

    assert loss.item() == pytest.approx(math.log(2))
