"""A Registry selects module classes by case-insensitive name."""

import pytest
import torch
from torch import nn

from geosave.ml.torch.model.chain.published import Published
from geosave.ml.torch.model.chain.registry import Registry


class Encoder(nn.Module):
    inputs = ("image",)
    outputs = ("pyramid",)

    channels: Published[int]

    def __init__(self, channels: int, depth: int = 2, pretrained: bool = True) -> None:
        super().__init__()
        self.channels = channels
        self.depth = depth

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        pyramid = image
        return pyramid


class Decoder(nn.Module):
    inputs = ("pyramid",)
    outputs = ("feature_map",)

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels

    def forward(self, pyramid: torch.Tensor) -> torch.Tensor:
        return pyramid


def test_registered_names_ignore_case_and_guide_failed_lookups():
    registry = Registry()
    registry.register("Tiny")(Encoder)

    assert registry["TINY"] is Encoder
    assert registry["tiny"] is Encoder
    with pytest.raises(KeyError, match="tiny"):
        registry["absent"]


def test_redefining_a_registered_class_replaces_it():
    # A notebook cell run twice defines a new class of the same name and module.
    registry = Registry()

    def define() -> type[nn.Module]:
        class Encoder(nn.Module):
            inputs = ("image",)
            outputs = ("pyramid",)

            def forward(self, image: torch.Tensor) -> torch.Tensor:
                return image

        return registry.register("tiny")(Encoder)

    define()
    second = define()

    assert registry["tiny"] is second


def test_another_class_under_a_taken_name_is_refused():
    registry = Registry()
    registry.register("tiny")(Encoder)

    with pytest.raises(TypeError, match="tiny"):
        registry.register("tiny")(Decoder)


def test_a_class_declaring_no_names_is_refused():
    class Unnamed(nn.Module):
        inputs = ("image",)

        def forward(self, image: torch.Tensor) -> torch.Tensor:
            return image

    with pytest.raises(TypeError, match="outputs"):
        Registry().register("unnamed")(Unnamed)


def test_names_that_do_not_fit_the_forward_are_refused():
    class Miscounted(nn.Module):
        inputs = ("image",)
        outputs = ("pyramid", "prefix_tokens")

        def forward(self, image: torch.Tensor) -> torch.Tensor:
            return image

    with pytest.raises(TypeError, match="outputs"):
        Registry().register("miscounted")(Miscounted)
