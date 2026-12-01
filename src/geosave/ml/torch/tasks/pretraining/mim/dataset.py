"""The unlabeled sample every dataset of masked image modelling returns."""

from typing import Protocol, TypedDict, runtime_checkable

import torch


class Sample(TypedDict):
    """One unlabeled chip, as every dataset this DataModule reads returns it.

    A collated batch holds the same keys with a leading batch axis.

    Attributes:
        inputs: Named model tensors without a batch axis. Pixel inputs end in
            `(band, y, x)`; temporal axes and separate context tensors follow
            the selected model's contract. Reconstruction targets are derived
            from the selected pixel input by the Module.
    """

    inputs: dict[str, torch.Tensor]


@runtime_checkable
class SampleDataset(Protocol):
    """A map-style dataset returning a `Sample` of this method."""

    def __len__(self) -> int:
        """Return the number of samples."""
        ...

    def __getitem__(self, index: int) -> Sample:
        """Return one sample satisfying the selected model's input contract."""
        ...
