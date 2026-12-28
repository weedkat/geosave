"""FixMatch learns from labelled pixels and confident weak-view predictions."""

import math

import pytest
import torch
from odc.geo import CRS

from geosave.geodata.raster.torch.geotensor import GeoTensor
from geosave.ml.torch import ModelBuilder, Module
from geosave.ml.torch.tasks.segmentation.fixmatch import SemSegModule


class PixelClassifier(Module):
    in_keys = ["image"]
    out_keys = ["logits"]

    def forward(self, image: GeoTensor):
        score = image.tensor[:, 0] - image.centroid[:, 0, None, None]
        return torch.stack((torch.zeros_like(score), score), dim=1)


@pytest.fixture
def module():
    model = ModelBuilder().add("model", PixelClassifier()).build()
    return SemSegModule(
        model, num_classes=2, nodata=255, confidence=0.95, unlabeled_weight=2.0
    )


def build_batch(weak, strong):
    image = GeoTensor(
        tensor=torch.ones(1, 1, 1, 2),
        transform=torch.tensor(
            [[[1, 0, -1], [0, -1, 1.5], [0, 0, 1]]], dtype=torch.float64
        ),
        crs=CRS("EPSG:4326"),
        batch_size=[1],
    )
    target = torch.tensor([[[0, 255]]])
    # Labelled centre is at 1 degree north, unlabelled centre on the equator.
    transform = image.transform.clone()
    transform[:, 1, 2] = 0.5
    return {
        "labeled": ({"image": image}, target),
        "unlabeled": {
            "weak": {"image": image.replace(tensor=weak, transform=transform)},
            "strong": {"image": image.replace(tensor=strong, transform=transform)},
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
