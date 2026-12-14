"""Param groups select a model's parameters by the first glob matching their names."""

import torch
from torch import nn

from geosave.ml.torch.optim.param_groups import group_parameters


def build_model() -> nn.Module:
    return nn.ModuleDict(
        {
            "encoder": nn.ModuleDict(
                {"stem": nn.Linear(2, 2), "block": nn.Linear(2, 2)}
            ),
            "head": nn.Linear(2, 1),
        }
    )


def test_groups_freeze_and_set_options_by_the_first_matching_pattern():
    model = build_model()

    groups = group_parameters(
        model,
        [
            {"params": "encoder.stem.*", "requires_grad": False},
            {"params": "encoder.*", "lr": 0.01},
            {"params": "*.bias", "weight_decay": 0.0},
        ],
    )
    optimizer = torch.optim.AdamW(groups, lr=0.1)

    assert not any(p.requires_grad for p in model["encoder"]["stem"].parameters())

    unmatched, encoder, bias = optimizer.param_groups
    assert unmatched["param_names"] == ["head.weight"]
    assert encoder["param_names"] == ["encoder.block.weight", "encoder.block.bias"]
    assert encoder["lr"] == 0.01
    assert bias["param_names"] == ["head.bias"]
    assert bias["weight_decay"] == 0.0


def test_without_groups_every_parameter_takes_the_optimizer_options():
    model = build_model()

    (group,) = torch.optim.SGD(group_parameters(model, None), lr=0.1).param_groups

    assert len(group["params"]) == len(list(model.parameters()))
