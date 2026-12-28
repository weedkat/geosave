"""Blend dense predictions on the grid of their source tensors."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from geosave.geodata.raster.xarray.transforms.merge import chip_weights
from geosave.typing import MergeWindow

if TYPE_CHECKING:
    from .chips import TensorChipper


class TensorMerger:
    """Restore dense chip outputs to the original size on the model's device.

    Args:
        chipper: The chipper that supplied the model inputs.
        window: Spatial taper for averaging overlaps. Disjoint chips copy
            directly into the result.
    """

    def __init__(
        self, chipper: TensorChipper, *, window: MergeWindow = "boxcar"
    ) -> None:
        self._chipper = chipper
        self._window = window
        self._pending = set(range(len(chipper)))
        self._output: torch.Tensor | None = None
        self._weight_sum: torch.Tensor | None = None
        self._chip_weights: torch.Tensor | None = None

    def _create_output(self, values: torch.Tensor) -> torch.Tensor:
        """Use the first prediction's device, batch axes and channel count."""
        chipper = self._chipper
        shape = (*values.shape[:-2], chipper.height, chipper.width)
        if not chipper.overlap_px:
            return values.new_empty(shape, dtype=torch.float32)

        # All channels and batch items share the same window positions.
        self._weight_sum = values.new_zeros(shape[-2:], dtype=torch.float32)
        self._chip_weights = torch.tensor(
            chip_weights(self._window, chipper.size), device=values.device
        )
        return values.new_zeros(shape, dtype=torch.float32)

    def add(self, index: int, values: torch.Tensor) -> bool:
        """Place one chip's predictions, discarding any padded rows and columns.

        Args:
            index: Index of the model input in the chipper.
            values: Predictions shaped `(*batch, channels, size, size)`.

        Returns:
            True if this chip completes the result, so `merge` can be called.
        """
        chipper = self._chipper
        if not 0 <= index < len(chipper):
            raise IndexError(f"Unknown chip index {index}.")
        if index not in self._pending:
            raise ValueError(f"Chip {index} has already been added.")

        size = chipper.size
        if (
            values.ndim != len(chipper.batch_size) + 3
            or values.shape[:-3] != chipper.batch_size
            or values.shape[-2:] != (size, size)
        ):
            raise ValueError(
                f"Expected chip predictions shaped (*batch, channels, {size}, {size})."
            )

        if self._output is None:
            self._output = self._create_output(values)
        elif values.shape[-3] != self._output.shape[-3]:
            raise ValueError("Every chip must have the same number of output channels.")

        top, left = chipper.locations[index]
        rows = slice(top, top + size)
        cols = slice(left, left + size)
        target = self._output[..., rows, cols]
        height, width = target.shape[-2:]
        valid = values[..., :height, :width]
        if self._chip_weights is None:
            target.copy_(valid)
        else:
            assert self._weight_sum is not None
            taper = self._chip_weights[:height, :width]
            target.addcmul_(valid, taper)
            self._weight_sum[rows, cols].add_(taper)
        self._pending.remove(index)
        return not self._pending

    def merge(self) -> torch.Tensor:
        """Return float32 `(*batch, channels, height, width)` after all chips arrive."""
        if self._pending or self._output is None:
            raise ValueError(f"Missing predictions for {len(self._pending)} chips.")
        if self._weight_sum is not None:
            self._output.div_(self._weight_sum)
            self._weight_sum = None
        return self._output
