from __future__ import annotations

import torch
from tensordict import TensorDict

from geosave.ml.torch import Module, ModelBuilder
from geosave.ml.torch.models.published import Published


class StubEncoder(Module):
    in_keys = ["image"]
    out_keys = ["pyramid"]

    input_size: Published[int | tuple[int, int]]

    def __init__(self) -> None:
        super().__init__()
        self.input_size = 16

    def forward(self, image):
        return TensorDict.from_pytree(
            [torch.rand(image.shape[0], 4, 14, 14)], batch_size=image.shape[:1]
        )


class StubDecoder(Module):
    in_keys = ["pyramid"]
    out_keys = ["feature_map"]

    feature_channels: Published[int]

    def __init__(self) -> None:
        super().__init__()
        self.feature_channels = 4

    def forward(self, pyramid):
        return pyramid.to_pytree()[0]


def test_earlier_modules_supply_the_feature_width_and_input_size() -> None:
    from geosave.ml.torch.models.modules import DenseHead

    model = (
        ModelBuilder()
        .add("encoder", StubEncoder)
        .add("decoder", StubDecoder)
        .add("head", DenseHead, out_channels=3)
        .build()
    )

    assert model(image=torch.rand(2, 3, 16, 16)).shape == (2, 3, 16, 16)
