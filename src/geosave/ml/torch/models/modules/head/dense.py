from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F
from tensordict.nn import dispatch

from geosave.ml.torch.models.composition.module import Module
from geosave.ml.torch.models.registry import HEAD


@HEAD.register("dense")
class DenseHead(Module):
    """Map one decoded feature map to per-pixel outputs.

    Optional convolution and dropout precede the final 1x1 projection.
    The head names the tensor `logits`. Its channels hold class scores for
    segmentation or continuous estimates for regression.

    Args:
        out_channels: Number of output channels.
        feature_channels: channel width of the decoded feature map. Auto-wired
            from whatever fills the 'decoder' slot during model construction; set
            it directly for standalone use.
        input_size: original input spatial size (H, W), or a single int for
            square. Auto-wired from the encoder. If the decoder's own output
            lands a few pixels off this size (patch-size quantization from the
            encoder), ``forward`` resizes to match. ``None`` skips the
            correction.
        hidden_channels: width of an optional 3x3 conv-BN-ReLU refinement; ``None``
            => linear head (1x1 projection only).
        shared_unit: Unit shared by all regression variables.
        dropout: Dropout2d probability before the projection; ``0.0`` => no dropout.
    """

    in_keys = ["feature_map"]
    out_keys = ["logits"]

    def __init__(
        self,
        out_channels: int,
        feature_channels: int,
        input_size: int | tuple[int, int] | None = None,
        hidden_channels: int | None = None,
        dropout: float = 0.0,
        shared_unit: str | None = None,
    ):
        super().__init__()
        if out_channels < 1:
            raise ValueError("out_channels must be positive")
        self.shared_unit = shared_unit
        in_channels = feature_channels
        self.input_size = (
            (input_size, input_size) if isinstance(input_size, int) else input_size
        )
        layers: list[nn.Module] = []
        if hidden_channels:
            layers += [
                nn.Conv2d(
                    in_channels, hidden_channels, kernel_size=3, padding=1, bias=False
                ),
                nn.BatchNorm2d(hidden_channels),
                nn.ReLU(inplace=True),
            ]
            in_channels = hidden_channels
        if dropout > 0.0:
            layers.append(nn.Dropout2d(dropout))
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=1))
        self.layers = nn.Sequential(*layers)

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict):
        """Project features to per-pixel outputs, resized to `input_size` if given."""
        feature_map = tensordict["feature_map"]
        # Example with input_size=224 and K output channels
        # [B, C, 112, 112] → [B, K, 112, 112] → [B, K, 224, 224]
        logits = self.layers(feature_map)

        if self.input_size is not None and logits.shape[-2:] != self.input_size:
            logits = F.interpolate(
                logits,
                size=self.input_size,
                mode="bilinear",
                align_corners=False,
            )

        tensordict["logits"] = logits
        return tensordict
