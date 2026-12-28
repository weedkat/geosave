"""Small batched raster inputs for task tests."""

import torch
from tensordict import TensorDict

from geosave.geodata.raster.torch.geotensor import GeoTensor


def image_batch(**inputs: torch.Tensor) -> TensorDict:
    size = next(iter(inputs.values())).shape[0]
    images = {}
    for name, pixels in inputs.items():
        images[name] = GeoTensor(
            tensor=pixels,
            transform=torch.eye(3, dtype=torch.float64).repeat(size, 1, 1),
            crs=None,
            batch_size=[size],
        )
    return TensorDict(images, batch_size=[size])
