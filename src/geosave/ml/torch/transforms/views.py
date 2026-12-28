"""Weak and strong views of unlabeled inputs for consistency training."""

from typing import TypedDict

from geosave.geodata.raster.torch.geotensor import GeoTensor

from .augmenter import DataKey, ImageAugmenter

type Inputs = dict[str, GeoTensor]


class Views(TypedDict):
    """An unlabeled batch as two views of the same pixels.

    Attributes:
        weak: Batched named tensors after the shared spatial augmentation.
        strong: The weak view's tensors with photometric perturbations drawn
            on top, on the same pixel geometry. Both views keep the source grid and dates.
    """

    weak: Inputs
    strong: Inputs


def augment_views(
    images: Inputs,
    augmenter: ImageAugmenter,
    strong_augmenter: ImageAugmenter,
) -> Views:
    """Draw one spatial augmentation, then a photometric one for the strong view.

    The strong view keeps the weak view's geometry, so a prediction on the
    weak view labels the strong view pixel by pixel.

    Args:
        images: Batched GeoTensors to augment together, keyed by input name.
        augmenter: Augmentation shared with labeled training.
        strong_augmenter: Photometric augmentation drawn for the strong view.

    Returns:
        The weak and the strong view; other tensors are shared by both.
    """
    keys: list[DataKey] = ["input" for _ in images]
    weak_tensors = augmenter(
        *(image.tensor for image in images.values()), data_keys=keys
    )
    strong_tensors = strong_augmenter(*weak_tensors, data_keys=keys)

    weak = {}
    strong = {}
    for (name, image), first, second in zip(
        images.items(), weak_tensors, strong_tensors, strict=True
    ):
        weak[name] = image.replace(tensor=first)
        strong[name] = image.replace(tensor=second)
    return {"weak": weak, "strong": strong}
