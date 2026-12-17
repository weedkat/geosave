from __future__ import annotations

import pytest
import torch

import geosave as gs


def test_granite_takes_precedence_over_components() -> None:
    model = gs.create_torch_model(
        "regression",
        architecture="ibm_granite_biomass",
        encoder="clay",
        decoder="dpt",
        encoder_args={"unused": True},
    )

    assert list(model.in_keys) == ["image"]
    assert list(model.config["modules"]) == ["model"]
    assert model["model"].out_keys == ["logits"]
    assert model.eval()(image=torch.rand(1, 6, 224, 224)).shape == (1, 1, 224, 224)


@pytest.mark.parametrize("in_channels,out_channels", [(3, 1), (6, 2)])
def test_granite_rejects_incompatible_channel_counts(in_channels, out_channels):
    with pytest.raises(ValueError, match="in_channels=6 and out_channels=1"):
        gs.create_torch_model(
            "regression",
            architecture="ibm_granite_biomass",
            in_channels=in_channels,
            out_channels=out_channels,
        )
