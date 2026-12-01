"""Batch segmentation samples and augment pixels and labels together while training."""

from collections.abc import Callable
from typing import Any

from lightning import LightningDataModule
from torch.utils.data import DataLoader

import geosave as gs

from geosave.ml.torch.transforms.mixing import CutMix
from geosave.ml.torch.transforms.augmenter import DataKey, ImageAugmenter

from .dataset import Sample, SampleDataset, Tile, TileDataset


class DataModule(LightningDataModule):
    """Feed supervised segmentation: training chips as tensors, evaluation tiles as xarray.

    ```text
    training batch      (inputs, target): {"image": (batch, band, y, x), ...}, (batch, y, x)
    evaluation batch    (tiles, labels): list[DataTree], list[DataArray], `gs.collate`d
    ```

    Training augments all configured input layers and their targets together.

    Args:
        train: Training dataset of chips.
        val: Validation dataset of tiles. None leaves the validation split unavailable.
        test: Test dataset of tiles. None leaves the test split unavailable.
        layers: Names of the pixel tensors in a sample's inputs to augment
            with the target, such as `["image"]`.
        augmentations: Kornia augmentations by ``name`` and ``init_args``, run
            on every layer and the target together while training.
        cutmix: Probability a training sample gets a box of its batch
            neighbour pasted in, pixels and labels alike, after augmentation.
        ignore_index: Label a target pixel takes where an augmentation
            invented it. Match the datasets' and the module's `ignore_index`.
        batch_size: Training samples per batch.
        eval_batch_size: Validation and test tiles per batch.
        num_workers: DataLoader worker processes.

    Examples:
        # LightningCLI YAML:
        data:
          class_path: geosave.ml.torch.tasks.segmentation.supervised.DataModule
          init_args:
            train: {class_path: ...supervised.RasterDataset, init_args: {...}}
            val: {class_path: ...supervised.RasterTileDataset, init_args: {...}}
            test: null
            layers: [image]
            augmentations:
              - {name: RandomHorizontalFlip, init_args: {p: 0.5}}
            cutmix: 0.0
            ignore_index: 255
            batch_size: 8
            eval_batch_size: 1
            num_workers: 4
    """

    def __init__(
        self,
        *,
        train: SampleDataset,
        val: TileDataset | None,
        test: TileDataset | None,
        layers: list[str],
        augmentations: list[dict[str, Any]],
        cutmix: float,
        ignore_index: int,
        batch_size: int,
        eval_batch_size: int,
        num_workers: int,
    ) -> None:
        super().__init__()
        self.train_dataset = train
        self.val_dataset = val
        self.test_dataset = test
        self.layers = layers
        self.cutmix = CutMix(cutmix)
        self.ignore_index = ignore_index
        self.batch_size = batch_size
        self.eval_batch_size = eval_batch_size
        self.num_workers = num_workers
        self.augmenter = ImageAugmenter(augmentations)

    def build_loader(
        self,
        dataset: Any,
        *,
        batch_size: int,
        shuffle: bool,
        collate_fn: Callable[[list[Any]], Any] | None = None,
    ) -> DataLoader[Any]:
        """Return a loader over any map-style dataset with this module's workers.

        Args:
            dataset: Map-style dataset, labeled or not.
            batch_size: Samples per batch.
            shuffle: Whether to draw samples in random order.
            collate_fn: Batching of samples; None stacks tensors as PyTorch does.
        """
        # A forked worker inherits open rasters and reader threads it cannot use.
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=collate_fn,
            num_workers=self.num_workers,
            multiprocessing_context="forkserver" if self.num_workers else None,
            persistent_workers=bool(self.num_workers),
        )

    def train_dataloader(self) -> Any:
        """Return shuffled training batches.

        Returns:
            DataLoader stacking `Sample` tuples along a leading batch axis;
            targets become `(batch, y, x)`.
        """
        return self.build_loader(
            self.train_dataset, batch_size=self.batch_size, shuffle=True
        )

    def val_dataloader(self) -> DataLoader[Tile]:
        """Return validation tiles in order, as lists of xarray objects.

        Raises:
            ValueError: No validation dataset was given.
        """
        if self.val_dataset is None:
            raise ValueError("pass val= to use a validation dataset")

        return self.build_loader(
            self.val_dataset,
            batch_size=self.eval_batch_size,
            shuffle=False,
            collate_fn=gs.collate,
        )

    def test_dataloader(self) -> DataLoader[Tile]:
        """Return test tiles in order, as lists of xarray objects.

        Raises:
            ValueError: No test dataset was given.
        """
        if self.test_dataset is None:
            raise ValueError("no test dataset; pass test= to the datamodule")

        return self.build_loader(
            self.test_dataset,
            batch_size=self.eval_batch_size,
            shuffle=False,
            collate_fn=gs.collate,
        )

    def transfer_batch_to_device(
        self, batch: Any, device: Any, dataloader_idx: int
    ) -> Any:
        """Move training batches to the device; leave evaluation tiles where they are.

        A tile is an xarray DataTree, which Lightning would rebuild as a plain
        mapping; the module moves each chip to the device as it cuts the tile.
        """
        trainer = self.trainer
        if trainer is not None and (
            trainer.validating or trainer.testing or trainer.sanity_checking
        ):
            return batch

        return super().transfer_batch_to_device(batch, device, dataloader_idx)

    def on_after_batch_transfer(self, batch: Sample, dataloader_idx: int) -> Sample:
        """Augment every pixel layer with the target while training.

        Args:
            batch: Collated samples.
            dataloader_idx: Lightning loader number.

        Returns:
            Samples with jointly transformed pixel layers and labels. Other
            inputs retain the context of the original observation.
        """
        if self.trainer is None or not self.trainer.training:
            return batch

        inputs, target = batch
        inputs = inputs.copy()
        # Reserve zero for unknown labels and the padding added by spatial transforms.
        shifted = (target + 1).masked_fill(target == self.ignore_index, 0).float()
        keys: list[DataKey] = ["input" for _ in self.layers]
        keys.append("mask")
        *images, shifted = self.augmenter(
            *(inputs[name] for name in self.layers), shifted, data_keys=keys
        )
        target = shifted.round().long() - 1
        target = target.masked_fill(target < 0, self.ignore_index)
        *images, target = self.cutmix(*images, target)
        inputs.update(zip(self.layers, images, strict=True))

        return inputs, target
