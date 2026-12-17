"""Prepare regression splits and build a prediction pipeline for the trained model."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, cast

import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader

import geosave as gs
from geosave.geodata.products.base import RasterProduct
from geosave.geodata.raster.sampling.merger import MergeWindow
from geosave.geodata.raster.transform.extent import Padding
from geosave.geodata.utils.datetime import Freq
from geosave.geodata.utils.storage import create_upath
from geosave.ml.pipeline.ingestion.raster.base import RasterIngestor
from geosave.ml.pipeline.preprocessing.raster.base import RasterPreprocessor, RasterStep
from geosave.ml.torch.models.composition.model import Model
from geosave.ml.torch.pipelines.regression import RegressionPipeline
from geosave.ml.torch.transforms.augmenter import Augmentation, DataKey, ImageAugmenter

from .dataset import RandomRegressionDataset, RegressionDataset

if TYPE_CHECKING:
    from .module import RegressionModule


class RegressionDataModule(LightningDataModule):
    """Train on measurements from named raster bands and release the same variables.

    Each row pairs one prepared image or series with one target file.
    Training draws one in-bounds crop per access. Validation and testing
    tile the inputs and score full targets in `variables` order.

    Args:
        table: CSV or Parquet file. Raster paths are relative to this table.
        raster_columns: Names of input raster columns.
        target_column: Column containing the path to the target file.
        split_column: Column containing train, val or test.
        ingestor: Products keyed by raster name, for example
            `{"image": gs.products.Sentinel2L2A(bands=["B04", "B08"])}`.
            Regional prediction uses them to fetch missing rasters. Omit
            for supplied rasters only.
        preprocessing: Input preparation shared with the release.
        preprocessing_outputs: Raster names to keep or a mapping from prepared
            keys to model keys. Omit to use all prepared rasters.
        temporal_freq: Prediction calendar bucket frequency, daily ("D") by default.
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
            Overlap applies only to evaluation and prediction.
        chip_padding: Fill evaluation inputs beyond the raster boundary
            by mirroring pixels ("reflect", default), repeating the nearest
            pixel ("edge") or copying from the opposite side ("wrap").
        merge_window: Blend overlapping estimates with a Hann window ("hann",
            default) to reduce seams from chip edges. Use "boxcar" for equal
            weights. Other tapers are "triang", "blackman", "hamming", "bartlett", "parzen",
            "bohman", "blackmanharris", "nuttall" and "barthann". The window
            only affects pixels covered by multiple chips.
            Validation, testing and prediction merge estimates. Training
            computes loss on individual chips.
        variables: Target band names in the model's output order.
        units: Optional output unit per variable, in the same order. Units
            describe the decoded values without converting them.
        augmentations: Training-only Kornia transforms applied jointly to inputs and
            targets. Photometric changes affect only the inputs.
        batch_size: Chips per batch.
        train_dataset_cls: Dataset drawing one paired training crop per row.
        eval_dataset_cls: Dataset tiling inputs for whole-source evaluation.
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
        ingestor: dict[str, RasterProduct] | None = None,
        preprocessing: Sequence[RasterStep] | None = None,
        preprocessing_outputs: list[str] | dict[str, str] | None = None,
        # Temporal grouping, chipping and merging
        temporal_freq: Freq = "D",
        temporal_size: int = 1,
        temporal_stride: int = 1,
        temporal_keep: Literal["first", "last"] = "last",
        temporal_missing: Literal["skip", "raise"] = "skip",
        chip_size: int,
        chip_overlap: int | float = 0,
        chip_padding: Literal["reflect", "edge", "wrap"] = "reflect",
        merge_window: MergeWindow = "hann",
        # Targets
        variables: list[str],
        units: list[str] | None = None,
        # Training
        augmentations: Sequence[Augmentation] | None = None,
        batch_size: int,
        num_workers: int = 0,
        train_dataset_cls: type[RandomRegressionDataset] = RandomRegressionDataset,
        eval_dataset_cls: type[RegressionDataset] = RegressionDataset,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.train_dataset_cls = train_dataset_cls
        self.eval_dataset_cls = eval_dataset_cls
        self.chip_size = chip_size
        self.chip_overlap = chip_overlap
        self.chip_padding: Padding = chip_padding
        self.merge_window: MergeWindow = merge_window
        self.variables = variables

        self.table = table
        self.raster_columns = raster_columns
        self.target_column = target_column
        self.split_column = split_column
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.augmenter = ImageAugmenter(augmentations) if augmentations else None

        self.ingestor = RasterIngestor(ingestor) if ingestor else None

        if not preprocessing and preprocessing_outputs is None:
            preprocessing_outputs = raster_columns
        self.preprocessor = RasterPreprocessor(
            preprocessing or [], outputs=preprocessing_outputs
        )

        if not variables or len(set(variables)) != len(variables):
            raise ValueError("regression needs one distinct name per variable")
        self.temporal_freq = temporal_freq
        self.temporal_size = temporal_size
        self.temporal_stride = temporal_stride
        self.temporal_keep: Literal["first", "last"] = temporal_keep
        self.temporal_missing: Literal["skip", "raise"] = temporal_missing
        self.units = units

    def create_pipeline(self, model: Model) -> RegressionPipeline:
        """Pair the trained model with the data preparation and task settings."""
        return RegressionPipeline(
            model,
            ingestor=self.ingestor,
            preprocessor=self.preprocessor,
            variables=self.variables,
            temporal_freq=self.temporal_freq,
            temporal_size=self.temporal_size,
            temporal_stride=self.temporal_stride,
            temporal_keep=self.temporal_keep,
            temporal_missing=self.temporal_missing,
            chip_size=self.chip_size,
            chip_overlap=self.chip_overlap,
            chip_padding=self.chip_padding,
            merge_window=self.merge_window,
            units=self.units,
        )

    def setup(self, stage: str) -> None:
        """Open train and val for fit, or the requested evaluation split."""
        module = cast("RegressionModule", getattr(self.trainer, "lightning_module"))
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
        for column in [*self.raster_columns, self.target_column]:
            rows[column] = [str(folder / path) for path in rows[column]]

        if stage == "fit":
            train = rows.loc[splits == "train"]
            if train.empty:
                raise ValueError(f"no rows for split 'train' in {self.table!r}")

            self.train_dataset = self.train_dataset_cls(
                train[self.raster_columns].to_dict("records"),
                train[self.target_column].tolist(),
                preprocessor=self.preprocessor,
                chip_size=self.chip_size,
                variables=self.variables,
                context_readers=module.model.context,
            )

        if stage in ("fit", "validate"):
            val = rows.loc[splits == "val"]
            if stage == "validate" and val.empty:
                raise ValueError(f"no rows for split 'val' in {self.table!r}")

            self.val_dataset = self.eval_dataset_cls(
                val[self.raster_columns].to_dict("records"),
                val[self.target_column].tolist(),
                preprocessor=self.preprocessor,
                chip_size=self.chip_size,
                chip_overlap=self.chip_overlap,
                chip_padding=self.chip_padding,
                variables=self.variables,
                context_readers=module.model.context,
            )

        if stage == "test":
            test = rows.loc[splits == "test"]
            if test.empty:
                raise ValueError(f"no rows for split 'test' in {self.table!r}")

            self.test_dataset = self.eval_dataset_cls(
                test[self.raster_columns].to_dict("records"),
                test[self.target_column].tolist(),
                preprocessor=self.preprocessor,
                chip_size=self.chip_size,
                chip_overlap=self.chip_overlap,
                chip_padding=self.chip_padding,
                variables=self.variables,
                context_readers=module.model.context,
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
        if self.trainer is None or not self.trainer.training:
            return batch

        pixels, context, target = batch

        if self.augmenter is not None:
            # New borders and measured zeros both have value 0 after a spatial
            # transform. Move a validity mask with the target to tell them apart.
            known = target.isfinite()
            data_keys: list[DataKey] = ["input" for _ in pixels]
            data_keys.extend(["mask", "mask"])
            *images, values, validity = self.augmenter(
                *pixels.values(),
                target.masked_fill(~known, 0),
                known.float(),
                data_keys=data_keys,
            )
            pixels = dict(zip(pixels, images, strict=True))
            target = values.masked_fill(validity == 0, torch.nan)

        if not target.isfinite().any():
            raise ValueError(
                "Training batch has no finite target "
                "values after augmentation. Check the targets and augmentations."
            )

        return pixels, context, target
