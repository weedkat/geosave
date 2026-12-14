"""Draw rectangular masks for CutMix and mix samples within them."""

from __future__ import annotations

import math

import torch


def draw_cutmix_masks(
    batch_size: int,
    shape: tuple[int, int],
    *,
    p: float = 1.0,
    scale: tuple[float, float] = (0.02, 0.4),
    ratio: tuple[float, float] = (0.3, 1 / 0.3),
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Draw one random rectangular CutMix mask per sample.

    Pasting is left to the caller, so images, labels and pseudo-labels move
    with the same mask in ``torch.where(mask, other, sample)``.

    Args:
        batch_size: Number of samples in the batch.
        shape: Height and width of the samples.
        p: Probability a sample gets a box; the others get an empty mask.
        scale: Range of the box area, as a fraction of the sample area.
        ratio: Range of the box aspect ratio (height over width), drawn
            log-uniformly.
        device: Device of the returned masks.

    Returns:
        Boolean ``(batch_size, height, width)`` masks, true inside each box.

    Examples:
        >>> masks = draw_cutmix_masks(len(image), image.shape[-2:], p=0.5)
        >>> mixed = torch.where(masks[:, None], image.roll(1, 0), image)
    """
    height, width = shape
    area = torch.empty(batch_size, device=device).uniform_(*scale) * height * width
    log_ratio = torch.empty(batch_size, device=device).uniform_(
        math.log(ratio[0]), math.log(ratio[1])
    )
    aspect = log_ratio.exp()

    # Box sides from area and aspect, kept inside the sample.
    box_height = (area * aspect).sqrt().round().clamp(1, height)
    box_width = (area / aspect).sqrt().round().clamp(1, width)
    top = (torch.rand(batch_size, device=device) * (height - box_height + 1)).floor()
    left = (torch.rand(batch_size, device=device) * (width - box_width + 1)).floor()

    rows = torch.arange(height, device=device)[None, :, None]
    columns = torch.arange(width, device=device)[None, None, :]
    inside_rows = (rows >= top[:, None, None]) & (
        rows < (top + box_height)[:, None, None]
    )
    inside_columns = (columns >= left[:, None, None]) & (
        columns < (left + box_width)[:, None, None]
    )
    drawn = torch.rand(batch_size, device=device) < p

    return inside_rows & inside_columns & drawn[:, None, None]


class CutMix(torch.nn.Module):
    """Paste one donor box jointly into images and targets.

    Args:
        p: Probability each sample receives a box from its batch neighbour.
    """

    def __init__(self, p: float = 1.0) -> None:
        super().__init__()
        self.p = p

    def forward(
        self, image: torch.Tensor, *targets: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """Return tensors mixed by the same box across all instants and bands.

        Args:
            image: Batched image ending in `(band, y, x)`.
            *targets: Other images or targets sharing batch and spatial axes.

        Returns:
            Mixed tensors in their input order, retaining their shapes.
        """
        if not self.p:
            return (image, *targets)

        height, width = image.shape[-2:]
        masks = draw_cutmix_masks(
            len(image), (height, width), p=self.p, device=image.device
        )

        mixed = []
        for tensor in (image, *targets):
            broadcast_masks = masks.reshape(
                len(masks), *([1] * (tensor.ndim - 3)), *masks.shape[-2:]
            )
            mixed.append(torch.where(broadcast_masks, tensor.roll(1, 0), tensor))

        return tuple(mixed)
