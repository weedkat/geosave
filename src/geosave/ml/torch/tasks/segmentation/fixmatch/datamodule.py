"""Batch labeled chips beside weak and strong views of unlabeled chips."""

from typing import Any, TypedDict

from torch.utils.data import DataLoader

from geosave.ml.torch.transforms.augmenter import ImageAugmenter
from geosave.ml.torch.transforms.views import Views, augment_views

from geosave.ml.torch.tasks.segmentation.supervised import (
    datamodule as supervised,
)
from geosave.ml.torch.tasks.segmentation.supervised.dataset import (
    Sample,
    SampleDataset,
    TileDataset,
)
from .dataset import UnlabeledDataset


class TrainingBatch(TypedDict):
    """One training step's batch, as the FixMatch DataModule finishes it.

    Attributes:
        labeled: Collated, augmented segmentation `Sample` with int64
            `(batch, y, x)` targets.
        unlabeled: Weak and strong views on matching pixel geometry.
    """

    labeled: Sample
    unlabeled: Views


class DataModule(supervised.DataModule):
    """Feed weak-to-strong semi-supervised segmentation.

    An unlabeled chip gives a weak view and a strong view perturbed further;
    strong augmentations must keep geometry, so weak-view pseudo-labels fit.
    Validation and test batches are those of supervised segmentation.

    Args:
        train: Labeled training dataset.
        val: Validation dataset. None leaves the validation split unavailable.
        test: Test dataset. None leaves the test split unavailable.
        unlabeled: Unlabeled training dataset.
        layers: Names of the pixel tensors augmented together, such as `["image"]`.
        augmentations: Kornia augmentations run on labeled batches with their
            target and on unlabeled pixel inputs.
        strong_augmentations: Kornia photometric augmentations drawn anew for
            the strong view, such as ``RandomGaussianNoise``.
        cutmix: Probability a labeled sample gets a box of its batch neighbour.
        ignore_index: Label of pixels an augmentation invented.
        batch_size: Samples per batch, labeled and unlabeled alike.
        eval_batch_size: Validation and test samples per batch.
        num_workers: DataLoader worker processes per loader.

    Examples:
        # LightningCLI YAML:
        data:
          class_path: geosave.ml.torch.tasks.segmentation.fixmatch.DataModule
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
        val: TileDataset | None,
        test: TileDataset | None,
        unlabeled: UnlabeledDataset,
        layers: list[str],
        augmentations: list[dict[str, Any]],
        strong_augmentations: list[dict[str, Any]],
        cutmix: float,
        ignore_index: int,
        batch_size: int,
        eval_batch_size: int,
        num_workers: int,
    ) -> None:
        super().__init__(
            train=train,
            val=val,
            test=test,
            layers=layers,
            augmentations=augmentations,
            cutmix=cutmix,
            ignore_index=ignore_index,
            batch_size=batch_size,
            eval_batch_size=eval_batch_size,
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
            "unlabeled": self.build_loader(
                self.unlabeled_dataset, batch_size=self.batch_size, shuffle=True
            ),
        }

    def on_after_batch_transfer(self, batch: Any, dataloader_idx: int) -> Any:
        """Finish a batch on its device.

        Args:
            batch: Labeled and unlabeled batches side by side while fitting,
                otherwise evaluation tiles.
            dataloader_idx: Lightning loader number.

        Returns:
            A `TrainingBatch` while fitting; evaluation batches as supervised
            segmentation finishes them.
        """
        # Lightning combines the two training loaders as a dict; evaluation tiles are a tuple.
        if not isinstance(batch, dict):
            return super().on_after_batch_transfer(batch, dataloader_idx)

        labeled = super().on_after_batch_transfer(batch["labeled"], dataloader_idx)
        unlabeled = augment_views(
            batch["unlabeled"],
            self.layers,
            self.augmenter,
            self.strong_augmenter,
        )

        return {"labeled": labeled, "unlabeled": unlabeled}
