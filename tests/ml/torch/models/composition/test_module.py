"""Native modules and wrapped networks use their own forward methods."""

import pytest
import torch
from tensordict import TensorDict

from geosave.ml.torch import Module


def test_inherited_wrap_runs_the_supplied_network():
    class Double(Module):
        in_keys = ["image"]
        out_keys = ["features"]

        def forward(self, tensordict):
            tensordict["features"] = 2 * tensordict["image"]
            return tensordict

    network = torch.nn.Linear(2, 2, bias=False)
    torch.nn.init.eye_(network.weight)
    wrapped = Double.wrap(network, in_keys=["image"], out_keys=["features"])

    image = torch.ones(1, 2)
    features = wrapped(image=image)
    torch.testing.assert_close(features, image)

    features.sum().backward()
    torch.testing.assert_close(network.weight.grad, torch.ones_like(network.weight))


def test_native_module_requires_forward():
    class Incomplete(Module):
        in_keys = ["image"]
        out_keys = ["features"]

    with pytest.raises(NotImplementedError, match="Incomplete.*forward"):
        Incomplete()(TensorDict({"image": torch.ones(1, 2)}, batch_size=[1]))
