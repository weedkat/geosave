"""The regression sample every dataset of this method returns."""

from typing import Protocol, TypedDict, runtime_checkable

import torch


class InputSample(TypedDict):
    """Named tensor arguments for one model call.

    Attributes:
        inputs: Named model tensors without a batch axis. Pixel inputs end in
            `(band, y, x)`; temporal axes and separate context tensors follow
            the selected model's contract.
    """

    inputs: dict[str, torch.Tensor]


class Sample(InputSample):
    """One labeled chip. Collation adds a batch axis to each tensor.

    Attributes:
        target: ``(variable, y, x)`` float32 physical values, NaN where unknown.
    """

    target: torch.Tensor


@runtime_checkable
class SampleDataset(Protocol):
    """A map-style dataset returning a regression `Sample`."""

    def __len__(self) -> int:
        """Return the number of samples."""
        ...

    def __getitem__(self, index: int) -> Sample:
        """Return one sample satisfying the selected model's input contract."""
        ...
