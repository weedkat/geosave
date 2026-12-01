"""The classification sample every dataset of this method returns."""

from typing import Protocol, TypedDict, runtime_checkable

import torch


class Sample(TypedDict):
    """One chip, as every dataset this DataModule reads returns it.

    A collated batch holds the same keys with a leading batch axis.

    Attributes:
        inputs: Named model tensors without a batch axis. Pixel inputs end in
            `(band, y, x)`; temporal axes and separate context tensors follow
            the selected model's contract.
        target: Scalar int64 class ID, the class's position in the head's
            `classes`. Collation produces `(batch,)` targets.
    """

    inputs: dict[str, torch.Tensor]
    target: torch.Tensor


@runtime_checkable
class SampleDataset(Protocol):
    """A map-style dataset returning a `Sample` of this method."""

    def __len__(self) -> int:
        """Return the number of samples."""
        ...

    def __getitem__(self, index: int) -> Sample:
        """Return one sample satisfying the selected model's input contract."""
        ...
