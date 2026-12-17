from __future__ import annotations

import torch

from geosave.ml.torch import Model


def test_a_small_cnn_feeds_the_unet_decoder_and_a_segmentation_head() -> None:
    model = Model.from_config(
        {
            "modules": {
                "encoder": {
                    "class_path": "geosave.ml.torch.models.modules.SmallCNN",
                    "init_args": {"in_channels": 4, "input_size": 64},
                },
                "decoder": {"class_path": "geosave.ml.torch.models.modules.Unet"},
                "head": {
                    "class_path": "geosave.ml.torch.models.modules.DenseHead",
                    "init_args": {"out_channels": 3},
                },
            },
            "selected_out_keys": ["logits"],
        }
    )

    assert model(image=torch.rand(2, 4, 64, 64)).shape == (2, 3, 64, 64)
