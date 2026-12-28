"""Read labelled images and release the classifier with its input preparation."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, cast

from lightning import LightningDataModule
from torch.utils.data import DataLoader

import geosave as gs
from geosave.geodata.io.storage import create_upath
from geosave.geodata.raster.products.base import RasterProduct
from geosave.ml.pipeline.preprocessing.raster.base import RasterStep
from geosave.ml.torch.models.module import Module
from geosave.ml.torch.pipelines.classification import ClassificationPipeline
from geosave.ml.torch.transforms.augmenter import Augmentation, ImageAugmenter
from geosave.typing import Freq

from .dataset import ClassificationDataset

if TYPE_CHECKING:
    from .module import ClassificationModule


class ClassificationDataModule(LightningDataModule):
    """Pair whole images with integer class IDs and build the released pipeline.

    Each class ID describes one complete temporal group. Spatial augmentation
    applies to training imagery only. You can build a prediction pipeline
    with `create_pipeline`. Built-in loading is unavailable because
    `ClassificationDataset` raises `NotImplementedError` during setup.

    Args:
        table: CSV or Parquet table. Image paths are relative to the table.
        raster_columns: Names of the input raster columns.
        target_column: Column containing an integer class ID for each row.
        split_column: Column containing train, val or test.
        products: Products keyed by raster name, for example
            `{"image": gs.products.Sentinel2L2A(bands=["B04", "B08"])}`.
            Regional prediction loads each product. Omit
            for supplied rasters only.
        preprocessing: Input preparation shared with the release.
        temporal_freq: Calendar bucket frequency, daily ("D") by default.
            Use "MS" for calendar months.
        temporal_size: Consecutive buckets per group (default 1). Set to 3 with
            `temporal_freq="MS"` for a three-month window.
        temporal_stride: Buckets between window starts. Defaults to 1.
        temporal_keep: Which observation to keep per raster in each bucket,
            "first" or "last" (default).
        temporal_missing: If any time series lacks an observation in a bucket,
            skip the window ("skip", default) or raise an error ("raise").
            Each labelled row must yield exactly one group.
        class_map: Consecutive IDs from zero mapped to class names.
        augmentations: Training-only Kornia transforms shared across image inputs.
        batch_size: Whole groups per batch.
        num_workers: DataLoader worker count. Zero loads in the main process.
    """

    def __init__(
        self,
        table: str,
        *,
        # Table
        raster_columns: list[str],
        target_column: str = "target",
        split_column: str = "split",
        # Input preparation
        products: dict[str, RasterProduct] | None = None,
        preprocessing: Sequence[RasterStep] | None = None,
        temporal_freq: Freq = "D",
        temporal_size: int = 1,
        temporal_stride: int = 1,
        temporal_keep: Literal["first", "last"] = "last",
        temporal_missing: Literal["skip", "raise"] = "skip",
        # Targets
        class_map: dict[int, str],
        # Training
        augmentations: Sequence[Augmentation] | None = None,
        batch_size: int,
        num_workers: int = 0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.table = table
        self.raster_columns = raster_columns
        self.target_column = target_column
        self.split_column = split_column
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.augmenter = ImageAugmenter(augmentations) if augmentations else None

        self.products = products

        self.preprocessing = list(preprocessing or [])

        if len(class_map) < 2 or set(class_map) != set(range(len(class_map))):
            raise ValueError(
                "class_map needs at least two consecutive class IDs from 0"
            )

        self.class_map = class_map
        self.temporal_freq = temporal_freq
        self.temporal_size = temporal_size
        self.temporal_stride = temporal_stride
        self.temporal_keep: Literal["first", "last"] = temporal_keep
        self.temporal_missing: Literal["skip", "raise"] = temporal_missing

    def create_pipeline(self, model: Module) -> ClassificationPipeline:
        """Pair the trained model with the data preparation and task settings."""
        return ClassificationPipeline(
            model,
            products=self.products,
            source_keys=list(self.raster_columns),
            preprocessing=self.preprocessing,
            class_map=self.class_map,
            temporal_freq=self.temporal_freq,
            temporal_size=self.temporal_size,
            temporal_stride=self.temporal_stride,
            temporal_keep=self.temporal_keep,
            temporal_missing=self.temporal_missing,
        )

    def setup(self, stage: str) -> None:
        """Open train and val for fit, or the requested evaluation split."""
        module = cast("ClassificationModule", getattr(self.trainer, "lightning_module"))
        if module.num_classes != len(self.class_map):
            raise ValueError(
                f"module num_classes={module.num_classes} differs from "
                f"the {len(self.class_map)} classes in class_map"
            )

        rows = gs.open_table(self.table)
        splits = rows[self.split_column]
        unknown = set(splits) - {"train", "val", "test"}
        if unknown:
            raise ValueError(f"unknown splits {sorted(unknown)} in {self.table!r}")

        folder = create_upath(self.table).parent
        for column in self.raster_columns:
            rows[column] = [str(folder / path) for path in rows[column]]

        if stage == "fit":
            train = rows.loc[splits == "train"]
            if train.empty:
                raise ValueError(f"no rows for split 'train' in {self.table!r}")

            self.train_dataset = ClassificationDataset(
                train[self.raster_columns].to_dict("records"),
                train[self.target_column].tolist(),
                preprocessing=self.preprocessing,
            )

        if stage in ("fit", "validate"):
            val = rows.loc[splits == "val"]
            if stage == "validate" and val.empty:
                raise ValueError(f"no rows for split 'val' in {self.table!r}")

            self.val_dataset = ClassificationDataset(
                val[self.raster_columns].to_dict("records"),
                val[self.target_column].tolist(),
                preprocessing=self.preprocessing,
            )

        if stage == "test":
            test = rows.loc[splits == "test"]
            if test.empty:
                raise ValueError(f"no rows for split 'test' in {self.table!r}")

            self.test_dataset = ClassificationDataset(
                test[self.raster_columns].to_dict("records"),
                test[self.target_column].tolist(),
                preprocessing=self.preprocessing,
            )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            multiprocessing_context="forkserver" if self.num_workers else None,
            persistent_workers=bool(self.num_workers),
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            multiprocessing_context="forkserver" if self.num_workers else None,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            multiprocessing_context="forkserver" if self.num_workers else None,
        )

    def on_after_batch_transfer(self, batch, dataloader_idx):
        if self.augmenter is None or self.trainer is None or not self.trainer.training:
            return batch

        images, target = batch
        augmented_tensors = self.augmenter(
            *(image.tensor for image in images.values()),
            data_keys=["input" for _ in images.keys()],
        )
        augmented = {
            name: image.replace(tensor=values)
            for (name, image), values in zip(
                images.items(), augmented_tensors, strict=True
            )
        }
        return images.replace(augmented), target
