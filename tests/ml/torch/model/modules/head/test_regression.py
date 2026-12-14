from __future__ import annotations

import torch

from geosave.ml.torch.model.chain.chain import ModelChain
from geosave.ml.torch.model.modules.head.regression import RegressionHead


def test_the_variables_fix_the_channel_count() -> None:
    head = RegressionHead(
        variables=["root_mass", "shoot_mass"], feature_channels=4, shared_unit="kg"
    )

    estimates = head(torch.rand(2, 4, 8, 8))

    assert estimates.shape == (2, 2, 8, 8)
    assert head.variables == ["root_mass", "shoot_mass"]
    assert head.shared_unit == "kg"


def test_a_downstream_module_reads_the_regression_estimates() -> None:
    chain = ModelChain.from_config(
        {
            "head": {
                "name": "regression",
                "init_args": {
                    "variables": ["biomass"],
                    "feature_channels": 4,
                    "shared_unit": "t/ha",
                },
            },
            "readout": {
                "class_path": "torch.nn.Identity",
                "inputs": ["estimates"],
                "outputs": ["biomass"],
            },
        }
    )

    assert chain.config["head"]["init_args"]["shared_unit"] == "t/ha"
    assert tuple(chain.inputs) == ("feature_map",)
    assert chain(feature_map=torch.rand(1, 4, 8, 8)).shape == (1, 1, 8, 8)
