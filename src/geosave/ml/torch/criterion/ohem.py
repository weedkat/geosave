"""Online hard-example mining criterion."""

import torch
import torch.nn.functional as F
from torch import nn


# Adapted from https://github.com/charlesCXK/TorchSemiSeg/blob/main/furnace/seg_opr/loss_opr.py
class ProbOhemCrossEntropy2d(nn.Module):
    """Cross-entropy over the hardest pixels only (online hard example mining).

    Rank valid pixels by the probability assigned to their target class,
    hardest first. Raise the cutoff when needed to keep at least `min_kept`
    valid pixels if available.

    Args:
        ignore_index: Label excluded from the loss.
        reduction: Reduction passed to `torch.nn.CrossEntropyLoss`.
        thresh: Initial upper bound on the target class probability.
        min_kept: Minimum number of valid pixels to keep. Zero disables mining.
        weight: Per-class rescaling weights passed to `torch.nn.CrossEntropyLoss`.
    """

    def __init__(
        self,
        ignore_index: int,
        reduction: str = "mean",
        thresh: float = 0.7,
        min_kept: int = 256,
        weight: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.ignore_index = ignore_index
        self.thresh = float(thresh)
        self.min_kept = int(min_kept)
        self.criterion = nn.CrossEntropyLoss(
            reduction=reduction, weight=weight, ignore_index=ignore_index
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute cross-entropy on the selected pixels.

        Args:
            pred: (B, C, H, W) class logits.
            target: (B, H, W) class labels.

        Returns:
            Loss reduced as configured, or a per-pixel loss with `reduction="none"`.
        """
        batch_size, num_classes, height, width = pred.size()
        flat_target = target.view(-1)
        valid_mask = flat_target.ne(self.ignore_index)
        # Ignored labels can fall outside the class axis.
        class_ids = flat_target * valid_mask.long()
        num_valid = valid_mask.sum()

        class_probs = F.softmax(pred, dim=1)
        class_probs = class_probs.transpose(0, 1).reshape(num_classes, -1)

        # Below min_kept valid pixels there is nothing to mine.
        if 0 < num_valid and self.min_kept <= num_valid:
            class_probs.masked_fill_(~valid_mask, 1)
            pixel_indices = torch.arange(len(flat_target), dtype=torch.long)
            target_probs = class_probs[class_ids, pixel_indices]

            threshold = self.thresh
            if self.min_kept > 0:
                hardest_first = target_probs.argsort()
                cutoff_pixel = hardest_first[self.min_kept - 1]
                if target_probs[cutoff_pixel] > self.thresh:
                    threshold = target_probs[cutoff_pixel]

                kept_mask = target_probs.le(threshold)
                class_ids = class_ids * kept_mask.long()
                valid_mask = valid_mask * kept_mask

        mined_target = class_ids.masked_fill_(~valid_mask, self.ignore_index)
        mined_target = mined_target.view(batch_size, height, width)

        return self.criterion(pred, mined_target)
