"""Paired sampling for dense training tasks."""

from typing import cast

import torch
from tensordict import TensorDict

from geosave.geodata.raster.torch.geotensor import GeoTensor
from geosave.geodata.raster.torch.transforms.crop import random_crop


def crop_pair(
    images: dict[str, GeoTensor], target: GeoTensor, size: int
) -> tuple[TensorDict, torch.Tensor]:
    """Crop aligned inputs and a target without reserving a model input name."""
    target_key = "target"
    while target_key in images:
        target_key = "_" + target_key

    pair = TensorDict({**images, target_key: target}, batch_size=[])
    crop = random_crop(pair, size)
    cropped_target = cast(GeoTensor, crop.pop(target_key))
    return crop, cropped_target.tensor
