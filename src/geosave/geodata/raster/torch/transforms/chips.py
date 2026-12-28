"""Cut fixed-size chips from a materialized raster or aligned model inputs."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import product

import torch
from tensordict import TensorDict
from torch.nn.functional import pad

from geosave.geodata.raster.torch.geotensor import GeoTensor
from geosave.geodata.raster.xarray.transforms.chips import chip_offsets, resolve_overlap
from geosave.typing import Padding

from .crop import map_rasters, spatial_shape


class TensorChipper[T: GeoTensor | TensorDict]:
    """Cut one spatial window per index, preserving batch axes and context.

    Args:
        inputs: A GeoTensor or a TensorDict of aligned rasters and context.
        size: Chip height and width in pixels.
        overlap: Shared pixel count or fraction of the chip size.
        mode: Padding for chips extending past the bottom or right edge.
        constant_value: Fill for constant padding.

    Attributes:
        locations: Top and left pixel offsets in row-major order.
        height: Original raster height, before padding.
        width: Original raster width, before padding.
    """

    def __init__(
        self,
        inputs: T,
        *,
        size: int,
        overlap: int | float = 0,
        mode: Padding = "reflect",
        constant_value: int | float = 0,
    ) -> None:
        self.inputs = inputs
        self.batch_size: torch.Size = inputs.batch_size
        self.height, self.width = spatial_shape(inputs)
        self.size = size
        self.overlap_px = resolve_overlap(size, overlap)
        self.mode = mode
        self.constant_value = constant_value

        tops = chip_offsets(self.height, size, self.overlap_px)
        lefts = chip_offsets(self.width, size, self.overlap_px)
        self.locations = list(product(tops, lefts))

        bottom = tops[-1] + size - self.height
        right = lefts[-1] + size - self.width
        if not (bottom or right):
            self._padded = inputs
            return

        torch_mode = {"edge": "replicate", "wrap": "circular"}.get(mode, mode)

        def pad_image(image: GeoTensor) -> GeoTensor:
            # Fold batch, time and band axes for two-dimensional torch padding.
            pixels = image.tensor
            padded = pad(
                pixels.reshape(-1, self.height, self.width),
                (0, right, 0, bottom),
                mode=torch_mode,
                value=constant_value if mode == "constant" else None,
            )
            return image.replace(
                tensor=padded.reshape(*pixels.shape[:-2], *padded.shape[-2:])
            )

        self._padded = map_rasters(inputs, pad_image)

    def __len__(self) -> int:
        return len(self.locations)

    def __iter__(self) -> Iterator[T]:
        for index in range(len(self)):
            yield self[index]

    def __getitem__(self, index: int) -> T:
        top, left = self.locations[index]

        def crop(image: GeoTensor) -> GeoTensor:
            return image.crop(top=top, left=left, height=self.size, width=self.size)

        return map_rasters(self._padded, crop)
