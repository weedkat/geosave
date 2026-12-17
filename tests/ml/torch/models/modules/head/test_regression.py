from __future__ import annotations

import torch
from tensordict.nn import dispatch

from geosave.ml.torch import Module
from geosave.ml.torch.models.composition.model import Model
from geosave.ml.torch.models.modules.head.dense import DenseHead


def test_the_dense_head_preserves_output_count_and_shared_unit() -> None:
    head = DenseHead(
        out_channels=2,
        feature_channels=4,
        shared_unit="kg",
    )

    estimates = head(torch.rand(2, 4, 8, 8))

    assert estimates.shape == (2, 2, 8, 8)
    assert head.shared_unit == "kg"


class Readout(Module):
    in_keys = ["logits"]
    out_keys = ["biomass"]

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict):
        tensordict["biomass"] = tensordict["logits"]
        return tensordict


def test_a_downstream_module_reads_the_regression_estimates() -> None:
    model = Model.from_config(
        {
            "modules": {
                "head": {
                    "class_path": "geosave.ml.torch.models.modules.DenseHead",
                    "init_args": {
                        "out_channels": 1,
                        "feature_channels": 4,
                        "shared_unit": "t/ha",
                    },
                },
                "readout": {
                    "class_path": f"{__name__}.Readout",
                },
            },
            "selected_out_keys": ["biomass"],
        }
    )

    assert model.config["modules"]["head"]["init_args"]["shared_unit"] == "t/ha"
    assert tuple(model.in_keys) == ("feature_map",)
    assert model(feature_map=torch.rand(1, 4, 8, 8)).shape == (1, 1, 8, 8)
