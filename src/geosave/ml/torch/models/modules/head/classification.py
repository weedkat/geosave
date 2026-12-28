from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDictBase

from geosave.ml.torch.models.module import Module
from geosave.ml.torch.models.registry import HEAD


@HEAD.register("classification")
class ClassificationHead(Module):
    """Map an encoder's deepest features to one class logit vector per sample.

    Averages the deepest pyramid level over its spatial axes, then projects it
    linearly.

    Args:
        num_classes: Number of classes. Class names belong to the labels,
            not to the model.
        pyramid_channels: Channel width of each pyramid level. Wired from the
            encoder during model construction.
        dropout: Dropout probability before the projection.

    Raises:
        ValueError: `num_classes` is below one.

    Examples:
        >>> head = ClassificationHead(num_classes=2, pyramid_channels=[768] * 4)
        >>> head.num_classes
        2
    """

    in_keys = ["pyramid"]
    out_keys = ["logits"]

    def __init__(
        self,
        num_classes: int,
        pyramid_channels: list[int],
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if num_classes < 1:
            raise ValueError(
                f"a classification head needs at least one class, got {num_classes}"
            )
        self.num_classes = num_classes
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(pyramid_channels[-1], num_classes)

    def forward(self, pyramid: TensorDictBase | list[torch.Tensor]) -> torch.Tensor:
        """Project the pooled deepest level to class logits."""
        if isinstance(pyramid, TensorDictBase):
            pyramid = pyramid.to_pytree()

        # Spatial averaging then projection gives one score per class per image.
        # [B, C, H, W] → [B, C, H·W] → [B, C] → [B, num_classes]
        pooled = pyramid[-1].flatten(2).mean(dim=-1)
        return self.projection(self.dropout(pooled))
