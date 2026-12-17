from __future__ import annotations

import torch
from tensordict import TensorDict
from tensordict.nn import dispatch

from geosave.ml.torch import Module
from geosave.ml.torch.models.composition.model import Model
from geosave.ml.torch.models.composition.published import Published


class StubEncoder(Module):
    in_keys = ["image"]
    out_keys = ["pyramid"]

    input_size: Published[int | tuple[int, int]]

    def __init__(self) -> None:
        super().__init__()
        self.input_size = 16

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict):
        image = tensordict["image"]
        tensordict["pyramid"] = TensorDict.from_pytree(
            [torch.rand(image.shape[0], 4, 14, 14)], batch_size=image.shape[:1]
        )
        return tensordict


class StubDecoder(Module):
    in_keys = ["pyramid"]
    out_keys = ["feature_map"]

    feature_channels: Published[int]

    def __init__(self) -> None:
        super().__init__()
        self.feature_channels = 4

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict):
        pyramid = tensordict["pyramid"]
        feature_map = pyramid.to_pytree()[0]
        tensordict["feature_map"] = feature_map
        return tensordict


def test_earlier_modules_supply_the_feature_width_and_input_size() -> None:
    model = Model.from_config(
        {
            "modules": {
                "encoder": {"class_path": f"{__name__}.StubEncoder"},
                "decoder": {"class_path": f"{__name__}.StubDecoder"},
                "head": {
                    "class_path": "geosave.ml.torch.models.modules.DenseHead",
                    "init_args": {"out_channels": 3},
                },
            },
            "selected_out_keys": ["logits"],
        }
    )

    assert model(image=torch.rand(2, 3, 16, 16)).shape == (2, 3, 16, 16)
