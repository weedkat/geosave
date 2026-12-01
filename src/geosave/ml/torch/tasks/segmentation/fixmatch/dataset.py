"""The unlabeled sample FixMatch reads beside supervised segmentation samples."""

from typing import Protocol, runtime_checkable

from geosave.ml.torch.tasks.segmentation.supervised.dataset import InputSample


@runtime_checkable
class UnlabeledDataset(Protocol):
    """A map-style dataset returning model-ready inputs without a target."""

    def __len__(self) -> int:
        """Return the number of samples."""
        ...

    def __getitem__(self, index: int) -> InputSample:
        """Return named tensors satisfying the selected model's contract."""
        ...
