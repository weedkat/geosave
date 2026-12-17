from __future__ import annotations

import torch.nn as nn
from tensordict import TensorDict
from tensordict.nn import dispatch

from geosave.ml.torch.models.composition.module import Module
from geosave.ml.torch.models.composition.published import Published
from geosave.ml.torch.models.registry import ENCODER


def _block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Halve the grid, then refine it: two 3x3 conv-BN-ReLU layers."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


@ENCODER.register("small_cnn")
class SmallCNN(Module):
    """A small untrained CNN encoder for training tests.

    Returns a four-level pyramid at strides 4, 8, 16 and 32, the layout the
    `unet` decoder reads.

    Args:
        in_channels: Input band count.
        input_size: Input spatial size the head resizes its logits to.
        width: Channels of the first level; each deeper level doubles them.
    """

    in_keys = ["image"]
    out_keys = ["pyramid"]

    pyramid_channels: Published[list[int]]
    pyramid_strides: Published[list[int]]
    input_size: Published[int | tuple[int, int]]

    def __init__(
        self,
        in_channels: int = 3,
        input_size: int | tuple[int, int] = 224,
        width: int = 16,
    ) -> None:
        super().__init__()
        self.pyramid_channels = [width * 2**level for level in range(4)]
        self.pyramid_strides = [4, 8, 16, 32]
        self.input_size = input_size
        self.stem = _block(in_channels, width // 2)
        widths = [width // 2, *self.pyramid_channels]
        self.levels = nn.ModuleList(
            _block(widths[level], widths[level + 1]) for level in range(4)
        )

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict):
        """Encode an image into four ever coarser feature maps."""
        image = tensordict["image"]

        # 224 × 224 input with default channels, finest to coarsest
        # stride       4             8             16            32
        # [C, H, W]    [16, 56, 56] → [32, 28, 28] → [64, 14, 14] → [128, 7, 7]
        x = self.stem(image)  # stride 2
        pyramid = []
        for level in self.levels:
            x = level(x)
            pyramid.append(x)

        tensordict["pyramid"] = TensorDict.from_pytree(
            pyramid, batch_size=image.shape[:1]
        )
        return tensordict
