"""Prepare unlabelled chips and hide patches of one named pixel input."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, cast

from lightning import LightningDataModule
from torch.utils.data import DataLoader

import geosave as gs
from geosave.geodata.raster.transform.extent import Padding
from geosave.geodata.utils.datetime import Freq
from geosave.geodata.utils.storage import create_upath
from geosave.ml.pipeline.preprocessing.raster.base import RasterPreprocessor, RasterStep
from geosave.ml.torch.models.composition.model import Model
from geosave.ml.torch.transforms.augmenter import Augmentation, ImageAugmenter
from geosave.ml.torch.transforms.masking import patch_mask

from .dataset import MIMDataset

if TYPE_CHECKING:
    from .module import MIMModule


class MIMDataModule(LightningDataModule):
    """Make reconstruction targets from unlabelled images or time series.

    Each row contributes all its temporal groups. Training draws new masks
    after augmentation. Validation and test repeat each chip's mask.
    Transfer the trained encoder to a downstream task for fine-tuning.

    Args:
        table: CSV or Parquet file with input paths relative to the table.
        raster_columns: Columns naming raster inputs.
        split_column: Column containing train, val or test.
        preprocessing: Steps to prepare the inputs before masking patches.
        preprocessing_outputs: Raster names to keep or a mapping from prepared
            keys to model keys. Omit to use all prepared rasters.
        temporal_freq: Calendar bucket frequency, daily ("D") by default.
            Use "MS" for calendar months.
        temporal_size: Consecutive buckets per group (default 1). Set to 3 with
            `temporal_freq="MS"` for a three-month window.
        temporal_stride: Buckets between window starts. Defaults to 1.
        temporal_keep: Which observation to keep per raster in each bucket,
            "first" or "last" (default).
        temporal_missing: Skip windows missing any dated input in any
            bucket ("skip", default) or raise an error ("raise").
        chip_size: Side length of each square chip in pixels.
        chip_overlap: Shared pixels per axis (integer) or fraction of the
            side in [0, 1) (float), rounded down to whole pixels. Defaults
            to 0. With 256-pixel chips, 0.25 shares 64 pixels and advances
            192 pixels per step.
        chip_padding: Mirror pixels ("reflect", default), repeat the edge
            ("edge"), copy from the opposite side ("wrap") or fill with a
            fixed value ("constant") beyond the raster boundary.
        chip_constant_value: Fill for `chip_padding="constant"`. Defaults to 0.
        variables: Names for reconstructed channels in the same order as the model.
        reconstruct: Prepared model input to mask and reconstruct.
        augmentations: Training-only Kornia transforms applied jointly to pixel inputs.
        mask_ratio: Fraction of patches to hide, rounded to a whole patch count.
        patch_size: Side of each square patch in pixels.
        batch_size: Chips per batch.
        num_workers: DataLoader worker count.
    """

    def __init__(
        self,
        table: str,
        *,
        # Table
        raster_columns: list[str],
        split_column: str = "split",
        # Input preparation
        preprocessing: Sequence[RasterStep] | None = None,
        preprocessing_outputs: list[str] | dict[str, str] | None = None,
        # Temporal grouping and chipping
        temporal_freq: Freq = "D",
        temporal_size: int = 1,
        temporal_stride: int = 1,
        temporal_keep: Literal["first", "last"] = "last",
        temporal_missing: Literal["skip", "raise"] = "skip",
        chip_size: int,
        chip_overlap: int | float = 0,
        chip_padding: Padding = "reflect",
        chip_constant_value: int | float = 0,
        # Targets
        variables: list[str],
        reconstruct: str = "image",
        # Training
        augmentations: Sequence[Augmentation] | None = None,
        mask_ratio: float = 0.6,
        patch_size: int = 16,
        batch_size: int,
        num_workers: int = 0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.table = table
        self.raster_columns = raster_columns
        self.split_column = split_column
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.reconstruct = reconstruct
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.augmenter = ImageAugmenter(augmentations) if augmentations else None

        if not preprocessing and preprocessing_outputs is None:
            preprocessing_outputs = raster_columns
        self.preprocessor = RasterPreprocessor(
            preprocessing or [], outputs=preprocessing_outputs
        )

        if not variables or len(set(variables)) != len(variables):
            raise ValueError("Name each reconstruction channel once in variables.")
        self.variables = variables
        self.temporal_freq = temporal_freq
        self.temporal_size = temporal_size
        self.temporal_stride = temporal_stride
        self.temporal_keep: Literal["first", "last"] = temporal_keep
        self.temporal_missing: Literal["skip", "raise"] = temporal_missing
        self.chip_size = chip_size
        self.chip_overlap = chip_overlap
        self.chip_padding: Padding = chip_padding
        self.chip_constant_value = chip_constant_value

    def open_dataset(
        self, raster_paths: list[dict[str, str]], model: Model
    ) -> MIMDataset:
        """Open one split and cut all its temporal groups into unlabelled chips."""
        return MIMDataset(
            raster_paths,
            self.preprocessor,
            model.context,
            temporal_freq=self.temporal_freq,
            temporal_size=self.temporal_size,
            temporal_stride=self.temporal_stride,
            temporal_keep=self.temporal_keep,
            temporal_missing=self.temporal_missing,
            chip_size=self.chip_size,
            chip_overlap=self.chip_overlap,
            chip_padding=self.chip_padding,
            chip_constant_value=self.chip_constant_value,
        )

    def setup(self, stage: str) -> None:
        """Open the training and validation splits for fit, or one evaluation split."""
        module = cast("MIMModule", getattr(self.trainer, "lightning_module"))
        model = module.model
        if (
            self.reconstruct not in model.in_keys
            or self.reconstruct in model.context
            or (
                self.preprocessor.outputs is not None
                and self.reconstruct not in self.preprocessor.outputs.values()
            )
        ):
            raise ValueError(
                f"reconstruct must name a pixel input of the model, "
                f"got {self.reconstruct!r}"
            )
        if module.variables != self.variables:
            raise ValueError(
                f"model variables {module.variables} must match data variables "
                f"{self.variables} in the same order"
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
            train = rows.loc[splits == "train", self.raster_columns]
            if train.empty:
                raise ValueError(f"no rows for split 'train' in {self.table!r}")
            self.train_dataset = self.open_dataset(train.to_dict("records"), model)

        if stage in ("fit", "validate"):
            val = rows.loc[splits == "val", self.raster_columns]
            if stage == "validate" and val.empty:
                raise ValueError(f"no rows for split 'val' in {self.table!r}")
            self.val_dataset = self.open_dataset(val.to_dict("records"), model)

        if stage == "test":
            test = rows.loc[splits == "test", self.raster_columns]
            if test.empty:
                raise ValueError(f"no rows for split 'test' in {self.table!r}")
            self.test_dataset = self.open_dataset(test.to_dict("records"), model)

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
        """Keep the augmented image as the target and hide patches in the model input."""
        pixels, context, indices = batch
        training = self.trainer is not None and self.trainer.training
        if training and self.augmenter is not None:
            images = self.augmenter(
                *pixels.values(), data_keys=["input" for _ in pixels]
            )
            pixels = dict(zip(pixels, images, strict=True))

        image = pixels[self.reconstruct]
        target = image.flatten(1, -3)
        if target.shape[1] != len(self.variables):
            raise ValueError(
                f"{self.reconstruct!r} has {target.shape[1]} channels. "
                "Name one variable per band and date in input order."
            )
        if not target.isfinite().all():
            raise ValueError(
                f"Non-finite values in {self.reconstruct!r}. Fill missing pixels "
                "during preprocessing before masking patches."
            )

        hidden = patch_mask(
            target,
            self.patch_size,
            self.mask_ratio,
            indices=None if training else indices,
        )
        masked = target.masked_fill(hidden, 0).reshape_as(image)
        return {**pixels, self.reconstruct: masked}, context, target, hidden
