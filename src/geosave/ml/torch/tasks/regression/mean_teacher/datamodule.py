"""Batch labeled chips beside weak and strong views of unlabeled chips."""

from typing import Any, TypedDict

from torch.utils.data import DataLoader

from geosave.ml.torch.transforms.augmenter import ImageAugmenter
from geosave.ml.torch.transforms.views import Views, augment_views

from geosave.ml.torch.tasks.regression.supervised import (
    datamodule as supervised,
)
from geosave.ml.torch.tasks.regression.supervised.dataset import (
    Sample,
    SampleDataset,
)
from .dataset import UnlabeledDataset


class TrainingBatch(TypedDict):
    """One training step's batch, as the Mean Teacher DataModule finishes it.

    Attributes:
        labeled: Collated, augmented regression `Sample` with floating
            `(batch, variable, y, x)` targets.
        unlabeled: Weak and strong views on matching pixel geometry.
    """

    labeled: Sample
    unlabeled: Views


class DataModule(supervised.DataModule):
    """Feed Mean Teacher regression: labeled chips beside unlabeled weak and strong views.

    The strong view adds photometric augmentations to the weak one, so both
    keep the same pixels in place. Validation and test batches are those of
    supervised regression.

    Args:
        train: Labeled training dataset.
        val: Validation dataset.
        test: Test dataset. None leaves the test split unavailable.
        unlabeled: Unlabeled training dataset.
        layers: Names of the pixel tensors augmented together, such as `["image"]`.
        augmentations: Kornia augmentations run on labeled and unlabeled chips.
        strong_augmentations: Kornia photometric augmentations of the strong
            view, such as ``RandomGaussianNoise``.
        batch_size: Samples per batch, labeled and unlabeled alike.
        num_workers: DataLoader worker processes per loader.

    Examples:
        # LightningCLI YAML:
        data:
          class_path: geosave.ml.torch.tasks.regression.mean_teacher.DataModule
          init_args:
            unlabeled: {class_path: my_project.Scenes}
            strong_augmentations:
              - {name: RandomGaussianNoise, init_args: {std: 0.1, p: 0.8}}
            ...  # the supervised DataModule's arguments
    """

    def __init__(
        self,
        *,
        train: SampleDataset,
        val: SampleDataset,
        test: SampleDataset | None,
        unlabeled: UnlabeledDataset,
        layers: list[str],
        augmentations: list[dict[str, Any]],
        strong_augmentations: list[dict[str, Any]],
        batch_size: int,
        num_workers: int,
    ) -> None:
        super().__init__(
            train=train,
            val=val,
            test=test,
            layers=layers,
            augmentations=augmentations,
            batch_size=batch_size,
            num_workers=num_workers,
        )
        self.unlabeled_dataset = unlabeled
        self.strong_augmenter = ImageAugmenter(strong_augmentations, photometric=True)

    def train_dataloader(self) -> dict[str, DataLoader[Any]]:
        """Return shuffled labeled and unlabeled batches, read side by side.

        Returns:
            DataLoaders keyed by `labeled` and `unlabeled`. Lightning combines
            their collated samples under those keys for the training hook.
        """
        return {
            "labeled": super().train_dataloader(),
            "unlabeled": self.build_loader(self.unlabeled_dataset, shuffle=True),
        }

    def on_after_batch_transfer(self, batch: Any, dataloader_idx: int) -> Any:
        """Finish a batch on its device.

        Args:
            batch: Labeled and unlabeled batches side by side while fitting,
                otherwise a collated `Sample`.
            dataloader_idx: Lightning loader number.

        Returns:
            A `TrainingBatch` while fitting; evaluation batches as supervised
            regression finishes them.
        """
        if "labeled" not in batch:
            return super().on_after_batch_transfer(batch, dataloader_idx)
        labeled = super().on_after_batch_transfer(batch["labeled"], dataloader_idx)
        unlabeled = augment_views(
            batch["unlabeled"]["inputs"],
            self.layers,
            self.augmenter,
            self.strong_augmenter,
        )
        return {"labeled": labeled, "unlabeled": unlabeled}
