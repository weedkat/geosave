"""Random spatial patches for masked image modelling."""

from math import ceil

import torch


def patch_mask(
    target: torch.Tensor,
    patch_size: int,
    mask_ratio: float,
    *,
    indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Choose patches independently per chip and hide them across all channels.

    Args:
        target: Prepared pixels shaped (batch, channel, y, x).
        patch_size: Patch side in pixels. Edge patches stop at the chip boundary.
        mask_ratio: Share of patches to hide, rounded to a whole number.
        indices: Chip indices for repeatable evaluation masks. None draws fresh masks.

    Returns:
        A boolean tensor shaped like the target, true at hidden pixels.
    """
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")

    batch, _, height, width = target.shape
    rows = ceil(height / patch_size)
    columns = ceil(width / patch_size)
    count = rows * columns
    hidden_count = round(mask_ratio * count)
    if not 0 < hidden_count < count:
        raise ValueError(
            f"mask_ratio={mask_ratio} hides {hidden_count} of {count} patches. "
            "Choose patch_size and mask_ratio to leave both hidden and visible patches."
        )

    if indices is None:
        scores = torch.rand(batch, count, device=target.device)
    else:
        # A chip keeps its mask across epochs, batch sizes and loader order.
        scores = torch.empty(batch, count)
        for row, index in zip(scores, indices.tolist(), strict=True):
            row.uniform_(generator=torch.Generator().manual_seed(index))
        scores = scores.to(target.device)

    selected = scores.argsort(dim=1)[:, :hidden_count]
    patches = torch.zeros_like(scores, dtype=torch.bool)
    patches.scatter_(1, selected, True)
    grid = patches.reshape(batch, 1, rows, columns)
    pixels = grid.repeat_interleave(patch_size, dim=2).repeat_interleave(
        patch_size, dim=3
    )
    return pixels[:, :, :height, :width].expand_as(target)
