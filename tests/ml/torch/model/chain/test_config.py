"""A ModuleConfig selects a class by registered name or class path, and completes its arguments."""

import torch
from torch import nn

from geosave.ml.torch.model.chain.config import ModuleConfig
from geosave.ml.torch.model.chain.published import Published


class Encoder(nn.Module):
    channels: Published[int]

    def __init__(self, channels: int, depth: int = 2, pretrained: bool = True) -> None:
        super().__init__()
        self.channels = channels
        self.depth = depth

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        pyramid = image
        return pyramid


class Decoder(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels

    def forward(self, pyramid: torch.Tensor) -> torch.Tensor:
        return pyramid


def test_a_completed_config_writes_out_published_arguments_before_standard_ones():
    spec = ModuleConfig(class_path=f"{__name__}.Decoder").complete(
        [{"encoder": Encoder(channels=8)}], {"channels": 3}
    )

    assert spec.init_args == {"channels": 8}
    assert isinstance(spec.build(), Decoder)


def test_a_release_turns_upstream_weights_off():
    spec = ModuleConfig(class_path=f"{__name__}.Encoder", init_args={"channels": 8})

    released = spec.complete([], {}).release()

    assert released == {
        "class_path": f"{__name__}.Encoder",
        "init_args": {"channels": 8, "depth": 2, "pretrained": False},
    }
    assert spec.init_args == {"channels": 8}
