from __future__ import annotations

import torch

from geosave.ml.torch import ModelChain


def test_the_head_ends_a_chain_under_its_registered_name() -> None:
    chain = ModelChain.from_config(
        {
            "head": {
                "name": "classification",
                "init_args": {"num_classes": 2, "pyramid_channels": [8, 16]},
            }
        }
    )
    pyramid = [torch.rand(2, 8, 14, 14), torch.rand(2, 16, 7, 7)]

    assert chain(pyramid=pyramid).shape == (2, 2)
