"""Weak and strong views of unlabeled inputs for consistency training."""

from typing import TypedDict

import torch

from geosave.geodata.raster.context.typing import ContextTensors

from .augmenter import DataKey, ImageAugmenter

type Inputs = dict[str, torch.Tensor]


class Views(TypedDict):
    """An unlabeled batch as two views of the same pixels.

    Attributes:
        weak: Batched named tensors after the shared spatial augmentation.
        strong: The weak view's tensors with photometric perturbations drawn
            on top, on the same pixel geometry. Context tensors pass through.
    """

    weak: Inputs
    strong: Inputs


def augment_views(
    pixels: Inputs,
    context: ContextTensors,
    augmenter: ImageAugmenter,
    strong_augmenter: ImageAugmenter,
) -> Views:
    """Draw one spatial augmentation, then a photometric one for the strong view.

    The strong view keeps the weak view's geometry, so a prediction on the
    weak view labels the strong view pixel by pixel.

    Args:
        pixels: Batched pixel tensors to augment together, keyed by input name.
        context: Named chip context tensors shared by both views.
        augmenter: Augmentation shared with labeled training.
        strong_augmenter: Photometric augmentation drawn for the strong view.

    Returns:
        The weak and the strong view; other tensors are shared by both.
    """
    keys: list[DataKey] = ["input" for _ in pixels]
    weak_pixels = augmenter(*pixels.values(), data_keys=keys)
    strong_pixels = strong_augmenter(*weak_pixels, data_keys=keys)

    weak = dict(zip(pixels, weak_pixels, strict=True))
    strong = dict(zip(pixels, strong_pixels, strict=True))
    return {"weak": {**weak, **context}, "strong": {**strong, **context}}
