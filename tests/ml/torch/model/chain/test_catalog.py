from __future__ import annotations

from typing import Annotated

import pytest
import torch
from torch import nn

from geosave.ml.torch.model.chain.catalog import list_modules
from geosave.ml.torch.model.chain.published import Published
from geosave.ml.torch.model.chain.registry import Registry

Features = Annotated[torch.Tensor, "features"]
Tokens = Annotated[torch.Tensor, "tokens"]
Decoded = Annotated[torch.Tensor, "decoded"]


class Encoder(nn.Module):
    inputs = ("image",)
    outputs = ("features", "tokens")

    feature_channels: Published[int]

    def __init__(self, feature_channels: int = 2) -> None:
        super().__init__()
        self.feature_channels = feature_channels

    def forward(self, image: torch.Tensor) -> tuple[Features, Tokens]:
        return image * 2, image


class Decoder(nn.Module):
    inputs = ("features", "tokens")
    outputs = ("decoded",)

    def __init__(self, feature_channels: int, depth: int) -> None:
        super().__init__()

    def forward(self, features: Features, tokens: Tokens) -> Decoded:
        return features * 2


class Head(nn.Module):
    inputs = ("decoded",)
    outputs = ("logits",)

    def __init__(self, feature_channels: int) -> None:
        super().__init__()

    def forward(self, decoded: Decoded) -> torch.Tensor:
        return decoded.sum()


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> Registry:
    registry = Registry()
    registry.register("tiny")(Encoder)
    registry.register("decode")(Decoder)
    registry.register("logits")(Head)
    monkeypatch.setattr("geosave.ml.torch.model.chain.catalog.MODULES", registry)
    return registry


def test_list_modules_shows_signatures_and_constructor_requirements(
    registry: Registry,
) -> None:
    modules = list_modules().loc["custom"]

    assert modules.loc["tiny", "class"] == "Encoder"
    assert modules.loc["tiny", "inputs"] == "image"
    assert modules.loc["tiny", "outputs"] == "features, tokens"
    assert "Tensor" in modules.loc["tiny", "forward"]
    assert modules.loc["tiny", "publishes"] == "feature_channels"
    # feature_channels comes from the encoder; depth only the caller can give.
    assert modules.loc["decode", "requires"] == "depth"
    assert modules.loc["logits", "requires"] == ""


def test_module_discovery_finds_compatible_library_stages() -> None:
    modules = list_modules()
    connections = list_modules("unet")

    assert modules.loc[("decoder", "unet"), "inputs"] == "pyramid"
    assert connections.loc[("before", "small_cnn"), "values"] == "pyramid"
    assert connections.loc[("after", "segmentation"), "values"] == "feature_map"


def test_a_module_connecting_to_nothing_lists_no_rows(registry: Registry) -> None:
    class Alone(nn.Module):
        inputs = ("pixels",)
        outputs = ("total",)

        def forward(self, pixels: torch.Tensor) -> torch.Tensor:
            return pixels.sum()

    registry.register("alone")(Alone)

    assert list_modules("alone").empty


def test_connections_require_all_inputs_under_their_chain_names(registry: Registry):
    class FeaturesOnly(nn.Module):
        inputs = ("image",)
        outputs = ("features",)

        def forward(self, image: torch.Tensor) -> Features:
            return image

    class Renamed(nn.Module):
        inputs = ("image",)
        outputs = ("hidden", "tokens")

        def forward(self, image: torch.Tensor) -> tuple[Features, Tokens]:
            return image, image

    registry.register("features_only")(FeaturesOnly)
    registry.register("renamed")(Renamed)

    connections = list_modules("decode")

    assert connections.loc[("before", "tiny"), "values"] == "features, tokens"
    assert connections.loc[("after", "logits"), "values"] == "decoded"
    assert ("before", "features_only") not in connections.index
    assert ("before", "renamed") not in connections.index
