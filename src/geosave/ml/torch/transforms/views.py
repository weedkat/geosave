"""Weak and strong views of unlabeled inputs for consistency training."""

from typing import TypedDict

import torch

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
    inputs: Inputs,
    layers: list[str],
    augmenter: ImageAugmenter,
    strong_augmenter: ImageAugmenter,
) -> Views:
    """Draw one spatial augmentation, then a photometric one for the strong view.

    The strong view keeps the weak view's geometry, so a prediction on the
    weak view labels the strong view pixel by pixel.

    Args:
        inputs: Batched named tensors of one unlabeled batch.
        layers: Names of the pixel tensors to augment together.
        augmenter: Augmentation shared with labeled training.
        strong_augmenter: Photometric augmentation drawn for the strong view.

    Returns:
        The weak and the strong view; other tensors are shared by both.
    """
    keys: list[DataKey] = ["input" for _ in layers]

    weak = dict(inputs)
    images = augmenter(*(weak[name] for name in layers), data_keys=keys)
    weak.update(zip(layers, images, strict=True))

    strong = dict(weak)
    images = strong_augmenter(*(strong[name] for name in layers), data_keys=keys)
    strong.update(zip(layers, images, strict=True))

    return {"weak": weak, "strong": strong}
