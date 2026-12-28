from __future__ import annotations

import torch
from tensordict import TensorDict

from geosave.ml.torch import Module


def test_the_head_ends_a_model_with_one_logit_vector_per_sample() -> None:
    model = Module.from_config(
        {
            "modules": {
                "head": {
                    "class_path": "geosave.ml.torch.models.modules.ClassificationHead",
                    "init_args": {"num_classes": 2, "pyramid_channels": [8, 16]},
                }
            },
        }
    )
    pyramid = TensorDict.from_pytree(
        [torch.rand(2, 8, 14, 14), torch.rand(2, 16, 7, 7)], batch_size=torch.Size([2])
    )

    assert model(pyramid=pyramid).shape == (2, 2)
