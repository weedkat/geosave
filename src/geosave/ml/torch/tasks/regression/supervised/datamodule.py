"""Batch regression samples and augment pixels and values together while training."""

from typing import Any

import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader

from geosave.ml.torch.transforms.augmenter import DataKey, ImageAugmenter

from .dataset import Sample, SampleDataset


class DataModule(LightningDataModule):
    """Feed supervised pixelwise regression from datasets returning a `Sample`.

    The Dataset supplies prepared inputs. Training augmentations move pixels
    and values together.

    Args:
        train: Training dataset.
        val: Validation dataset.
        test: Test dataset. None leaves the test split unavailable.
        layers: Names of the pixel tensors in `sample["inputs"]` to augment
            with the target, such as `["image"]`.
        augmentations: Kornia augmentations by ``name`` and ``init_args``, run
            on the pixel inputs and the target together while training.
        batch_size: Samples per batch.
        num_workers: DataLoader worker processes.

    Examples:
        # LightningCLI YAML:
        data:
          class_path: geosave.ml.torch.tasks.regression.supervised.DataModule
          init_args:
            train: {class_path: my_project.Biomass, init_args: {split: train}}
            val: {class_path: my_project.Biomass, init_args: {split: val}}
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

    def build_loader(self, dataset: Any, *, shuffle: bool) -> DataLoader[Any]:
        """Return a loader over any map-style dataset with this module's batching.

        Args:
            dataset: Map-style dataset, labeled or not.
            shuffle: Whether to draw samples in random order.
        """
        # A forked worker inherits open rasters and reader threads it cannot use.
        return DataLoader(
            dataset,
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
            axis; targets become `(batch, variable, y, x)`.
        """
        return self.build_loader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader[Sample]:
        """Return validation batches in chip order.

        Returns:
            DataLoader collating `Sample` dictionaries without shuffling.
        """
        return self.build_loader(self.val_dataset, shuffle=False)

    def test_dataloader(self) -> DataLoader[Sample]:
        """Return test batches in chip order.

        Returns:
            DataLoader collating test `Sample` dictionaries without shuffling.

        Raises:
            ValueError: No test dataset was given.
        """
        if self.test_dataset is None:
            raise ValueError("no test dataset; pass test= to the datamodule")
        return self.build_loader(self.test_dataset, shuffle=False)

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
            # Availability belongs to target values, independently of inputs.
            known = torch.isfinite(target)
            keys: list[DataKey] = ["input" for _ in names]
            keys.extend(["mask", "mask"])
            *images, values, known = self.augmenter(
                *(inputs[name] for name in names),
                target.masked_fill(~known, 0),
                known.float(),
                data_keys=keys,
            )
            target = torch.where(known > 0.5, values, torch.nan)
            inputs.update(zip(names, images, strict=True))
        return {"inputs": inputs, "target": target}
