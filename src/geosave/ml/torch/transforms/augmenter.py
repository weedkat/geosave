"""Construct native Kornia augmentation from training configuration."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, cast

import kornia.augmentation as K
import torch
from kornia.augmentation._2d.intensity.base import IntensityAugmentationBase2D
from kornia.augmentation.base import _AugmentationBase
from kornia.constants import DataKey as KorniaDataKey
from kornia.constants import Resample

DataKey = Literal[
    "input",
    "mask",
    "bbox",
    "bbox_xyxy",
    "bbox_xywh",
    "keypoints",
    "class",
]


def build_augmentation_pipeline(
    augmentations: list[dict[str, Any]],
) -> list[_AugmentationBase | K.ImageSequential]:
    """Construct Kornia transforms from their names and constructor arguments.

    Nested `AugmentationSequential` configs retain their own constructor options.
    The configuration is left unchanged.

    Args:
        augmentations: Ordered Kornia class names and optional `init_args`.
            Nested `AugmentationSequential` entries hold their child configs
            under `augmentations`.

    Returns:
        Constructed augmentation modules in configuration order. Construction
        does not apply them to tensors or draw a sample's random parameters.

    Raises:
        AttributeError: An augmentation name is absent from Kornia.
    """
    transforms = []
    for step in augmentations:
        augmentation = getattr(K, step["name"])
        options = dict(step.get("init_args", {}))
        if step["name"] == "AugmentationSequential":
            transforms.append(
                K.AugmentationSequential(
                    *build_augmentation_pipeline(step.get("augmentations", [])),
                    **options,
                )
            )
        else:
            transforms.append(augmentation(**options))
    return transforms


class ImageAugmenter(torch.nn.Module):
    """Apply YAML-configured Kornia augmentation jointly to images and targets.

    Supported data keys:
        - `input`: Image tensors; the first tensor must be an image.
        - `mask`: Raster masks, transformed with nearest-neighbor interpolation.
        - `bbox`: Four pixel corner points per box, shaped `(B, N, 4, 2)`.
        - `bbox_xyxy`: Pascal VOC pixel boxes `(xmin, ymin, xmax, ymax)`.
        - `bbox_xywh`: COCO pixel boxes `(xmin, ymin, width, height)`.
        - `keypoints`: Pixel points `(x, y)`.
        - `class`: Class labels, passed through unchanged.

    Box clipping and removal remain the training method's job.

    Args:
        augmentations: Kornia transforms and their constructor arguments.
        photometric: Require intensity transforms that preserve pixel geometry.
        mask_fill: Value of mask pixels a spatial transform invents, such as a
            segmentation task's `ignore_index`; None keeps Kornia's 0.

    Raises:
        AttributeError: A transform name is absent from Kornia.
        ValueError: `photometric` is requested with a spatial transform.
    """

    def __init__(
        self,
        augmentations: list[dict[str, Any]],
        *,
        photometric: bool = False,
        mask_fill: float | None = None,
    ) -> None:
        super().__init__()
        self.mask_fill = mask_fill
        self.pipeline = K.AugmentationSequential(
            *build_augmentation_pipeline(augmentations),
            data_keys=None,
            extra_args={
                KorniaDataKey.MASK: {
                    "resample": Resample.NEAREST,
                    "align_corners": None,
                }
            },
        )
        if photometric and any(
            isinstance(module, _AugmentationBase)
            and not isinstance(module, IntensityAugmentationBase2D)
            for module in self.pipeline.modules()
        ):
            raise ValueError("Photometric augmentations must preserve pixel geometry.")

    def forward(
        self,
        *tensors: torch.Tensor,
        data_keys: Sequence[DataKey],
    ) -> tuple[torch.Tensor, ...]:
        """Apply one augmentation draw to the supplied images and targets together.

        Args:
            *tensors: Images and targets in `data_keys` order. The first is an
                image whose geometry determines the draw. Batched images may
                have leading temporal axes, shaped `(B, ..., band, y, x)`;
                every instant shares spatial geometry.
            data_keys: Format of each tensor.

        Returns:
            The tensors in input order.

        Raises:
            ValueError: The key count differs from the tensor count, or the
                first key is not `input`.
        """
        if len(data_keys) != len(tensors):
            raise ValueError("data_keys must match the number of tensors.")

        if data_keys[0] != "input":
            raise ValueError("The first tensor must be an `input` image.")

        image = tensors[0]
        inputs = list(tensors)

        # Joint geometry folds time into channels; normalization folds it into
        # the batch instead, in the model recipe transforms.
        folded_shapes = {}
        unsqueezed_indices = []
        for index, (tensor, key) in enumerate(zip(inputs, data_keys, strict=True)):
            if key == "input" and tensor.ndim > 4:
                folded_shapes[index] = tensor.shape[1:-2]
                inputs[index] = tensor.flatten(1, -3)
            elif key == "mask" and tensor.ndim == 3 and image.ndim >= 4:
                unsqueezed_indices.append(index)
                inputs[index] = tensor.unsqueeze(1)

        # Kornia pads every pixel a spatial transform invents, such as a
        # rotated corner, with 0, and only RandomAffine accepts another fill.
        # 0 is a real class here, so shift the classes up by one: after the
        # transform, 0 can only be an invented pixel, which becomes
        # `mask_fill` (the task's ignore_index) and is left out of the loss.
        shifted_indices = []
        if self.mask_fill is not None:
            for index, key in enumerate(data_keys):
                if key == "mask":
                    shifted_indices.append(index)
                    inputs[index] = inputs[index] + 1

        # DataModules are not nn.Modules, so Lightning does not move their
        # augmentation buffers when it moves the training model.
        self.pipeline.to(image.device)
        result = self.pipeline(*inputs, data_keys=list(data_keys))

        # Kornia returns a bare tensor for a single input.
        if isinstance(result, torch.Tensor):
            outputs = [result]
        else:
            outputs = list(cast(list[torch.Tensor], result))

        for index, shape in folded_shapes.items():
            outputs[index] = outputs[index].unflatten(1, shape)

        for index in unsqueezed_indices:
            outputs[index] = outputs[index].squeeze(1)

        for index in shifted_indices:
            shifted_mask = outputs[index]
            outputs[index] = (shifted_mask - 1).masked_fill(
                shifted_mask == 0, self.mask_fill
            )

        return tuple(outputs)
