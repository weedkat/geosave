"""Batch classification samples and augment their pixels while training."""

from typing import Any, cast

from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset

from geosave.ml.torch.transforms.augmenter import DataKey, ImageAugmenter

from .dataset import Sample, SampleDataset


class DataModule(LightningDataModule):
    """Feed supervised classification from datasets returning a `Sample`.

    The Dataset supplies prepared inputs. The DataModule augments training
    batches on the device.

    Args:
        train: Training dataset.
        val: Validation dataset.
        test: Test dataset. None leaves the test split unavailable.
        layers: Names of the pixel tensors in `sample["inputs"]` that share
            training augmentations, such as `["image"]`.
        augmentations: Kornia augmentations by ``name`` and ``init_args``, run
            on the pixel inputs while training.
        batch_size: Samples per batch.
        num_workers: DataLoader worker processes.

    Examples:
        # LightningCLI YAML:
        data:
          class_path: geosave.ml.torch.tasks.classification.supervised.DataModule
          init_args:
            train: {class_path: my_project.LandCover, init_args: {split: train}}
            val: {class_path: my_project.LandCover, init_args: {split: val}}
    """

    def __init__(
        self,
        *,
        train: SampleDataset,
        val: SampleDataset,
        test: SampleDataset | None,
        layers: list[str],
        augmentations: list[dict[str, Any]],
        batch_size: int,
        num_workers: int,
    ) -> None:
        super().__init__()
        self.layers = layers
        self.train_dataset = train
        self.val_dataset = val
        self.test_dataset = test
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
            DataLoader collating `Sample` dictionaries with a leading batch
            axis; class targets become `(batch,)`.
        """
        return self._loader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader[Sample]:
        """Return validation batches in chip order.

        Returns:
            DataLoader collating `Sample` dictionaries without shuffling.
        """
        return self._loader(self.val_dataset, shuffle=False)

    def test_dataloader(self) -> DataLoader[Sample]:
        """Return test batches in chip order.

        Returns:
            DataLoader collating test `Sample` dictionaries without shuffling.

        Raises:
            ValueError: No test dataset was given.
        """
        if self.test_dataset is None:
            raise ValueError("no test dataset; pass test= to the datamodule")
        return self._loader(self.test_dataset, shuffle=False)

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
        target = batch["target"]
        if self.trainer is not None and self.trainer.training:
            keys: list[DataKey] = ["input" for _ in names]
            keys.append("class")
            *images, target = self.augmenter(
                *(inputs[name] for name in names), target, data_keys=keys
            )
            inputs.update(zip(names, images, strict=True))
        return {"inputs": inputs, "target": target}
