"""ResNet feature pyramids for classification and dense prediction."""

from __future__ import annotations

from typing import cast

import timm
from tensordict import TensorDict
from tensordict.nn import dispatch
from timm.models import FeatureInfo

from geosave.ml.torch.models.composition.module import Module
from geosave.ml.torch.models.composition.published import Published
from geosave.ml.torch.models.registry import ENCODER


@ENCODER.register("resnet18")
class ResNet18(Module):
    """Extract four ResNet-18 feature maps at strides 4, 8, 16 and 32.

    Args:
        in_channels: Number of image bands. Defaults to RGB.
        input_size: Chip side or spatial shape used to restore dense outputs.
        weights: timm checkpoint identifier for ResNet-18.
        pretrained: Load ImageNet weights and adapt the input convolution
            to the band count. Defaults to random initialization.
    """

    config_overrides = {"pretrained": False}

    in_keys = ["image"]
    out_keys = ["pyramid"]
    MODEL_SPECS = ("resnet18.a1_in1k",)

    pyramid_channels: Published[list[int]]
    pyramid_strides: Published[list[int]]
    input_size: Published[int | tuple[int, int]]
    vit_adapter: Published[bool]

    def __init__(
        self,
        in_channels: int = 3,
        input_size: int | tuple[int, int] = 224,
        weights: str = "resnet18.a1_in1k",
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        if weights not in self.MODEL_SPECS:
            raise ValueError(
                f"Unknown ResNet-18 weights {weights!r}. Choose from {self.MODEL_SPECS}"
            )
        self.model = timm.create_model(
            weights,
            pretrained=pretrained,
            in_chans=in_channels,
            features_only=True,
            out_indices=(1, 2, 3, 4),
        )
        features = cast(FeatureInfo, self.model.feature_info)
        self.pyramid_channels = features.channels()
        self.pyramid_strides = features.reduction()
        self.input_size = input_size
        self.vit_adapter = False

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict):
        """Return feature maps from the four residual stages, finest first."""
        image = tensordict["image"]

        # 224 × 224 input with default channels, finest to coarsest
        # stride       4             8             16            32
        # [C, H, W]    [64, 56, 56] → [128, 28, 28] → [256, 14, 14] → [512, 7, 7]
        pyramid = self.model(image)
        tensordict["pyramid"] = TensorDict.from_pytree(
            pyramid, batch_size=image.shape[:1]
        )
        return tensordict
