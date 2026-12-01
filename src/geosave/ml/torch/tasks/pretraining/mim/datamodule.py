"""Batch unlabeled samples and augment their pixels while training."""

from typing import Any, cast

from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset

from geosave.ml.torch.transforms.augmenter import DataKey, ImageAugmenter

from .dataset import Sample, SampleDataset


class DataModule(LightningDataModule):
    """Feed masked image modelling from unlabeled datasets returning a `Sample`.

    The Dataset supplies prepared inputs. The DataModule augments training
    batches on the device.

    Args:
        train: Training dataset.
        val: Validation dataset.
        layers: Names of the pixel tensors in `sample["inputs"]` that share
            training augmentations, such as `["image"]`.
        augmentations: Kornia augmentations by ``name`` and ``init_args``,
            run jointly on pixel inputs while
            training.
        batch_size: Samples per batch.
        num_workers: DataLoader worker processes.

    Examples:
        # LightningCLI YAML:
        data:
          class_path: geosave.ml.torch.tasks.pretraining.mim.DataModule
          init_args:
            train: {class_path: my_project.Scenes, init_args: {split: train}}
            val: {class_path: my_project.Scenes, init_args: {split: val}}
    """

    def __init__(
        self,
        *,
        train: SampleDataset,
        val: SampleDataset,
        layers: list[str],
        augmentations: list[dict[str, Any]],
        batch_size: int,
        num_workers: int,
    ) -> None:
        super().__init__()
        self.layers = layers
        self.train_dataset = train
        self.val_dataset = val
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.augmenter = ImageAugmenter(augmentations)

    def _loader(self, dataset: SampleDataset, *, shuffle: bool) -> DataLoader[Sample]:
        # A forked worker inherits open rasters and reader threads it cannot use.
        return DataLoader(
            cast(Dataset[Sample], dataset),
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            multiprocessing_context="forkserver" if self.num_workers else None,
            persistent_workers=bool(self.num_workers),
        )

    def train_dataloader(self) -> Any:
        """Return shuffled training batches.

        Returns:
            DataLoader collating unlabeled `Sample` dictionaries with a
            leading batch axis on inputs.
        """
        return self._loader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader[Sample]:
        """Return validation batches in chip order.

        Returns:
            DataLoader collating unlabeled `Sample` dictionaries without
            shuffling.
        """
        return self._loader(self.val_dataset, shuffle=False)

    def on_after_batch_transfer(self, batch: Sample, dataloader_idx: int) -> Sample:
        """Augment training batches and pass through prepared evaluation samples.

        Args:
            batch: Collated model-ready samples.
            dataloader_idx: Lightning loader number.

        Returns:
            Prepared samples with context inputs preserved. Input availability
            remains the Dataset/model contract; values are not repaired.
        """
        inputs = dict(batch["inputs"])
        names = self.layers
        if self.trainer is not None and self.trainer.training:
            keys: list[DataKey] = ["input"] * len(names)
            images = self.augmenter(*(inputs[name] for name in names), data_keys=keys)
            inputs.update(zip(names, images, strict=True))
        return {"inputs": inputs}
