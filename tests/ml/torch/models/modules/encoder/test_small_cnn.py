from __future__ import annotations

import torch

from geosave.ml.torch import ModelBuilder


def test_a_small_cnn_feeds_the_unet_decoder_and_a_segmentation_head() -> None:
    from geosave.ml.torch.models.modules import SmallCNN, Unet, DenseHead

    model = (
        ModelBuilder()
        .add("encoder", SmallCNN, in_channels=4, input_size=64)
        .add("decoder", Unet)
        .add("head", DenseHead, out_channels=3)
        .build()
    )

    assert model(image=torch.rand(2, 4, 64, 64)).shape == (2, 3, 64, 64)
