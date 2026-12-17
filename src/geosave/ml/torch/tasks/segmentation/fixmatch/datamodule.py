"""Pair labelled segmentation chips with two views of unlabelled chips."""

from collections.abc import Sequence
from typing import Literal

from torch.utils.data import DataLoader

import geosave as gs
from geosave.geodata.products.base import RasterProduct
from geosave.geodata.raster.sampling.merger import MergeWindow
from geosave.geodata.utils.datetime import Freq
from geosave.geodata.utils.storage import create_upath
from geosave.ml.pipeline.preprocessing.raster.base import RasterStep
from geosave.ml.torch.tasks.segmentation.supervised.datamodule import (
    SemSegDataModule as SupervisedSemSegDataModule,
)
from geosave.ml.torch.transforms.augmenter import Augmentation, ImageAugmenter
from geosave.ml.torch.transforms.views import augment_views

from ..supervised.dataset import RandomSemSegDataset, SemSegDataset
from .dataset import UnlabeledDataset


class SemSegDataModule(SupervisedSemSegDataModule):
    """Read a supervised table and a second table of training imagery.

    Each fit step pairs a supervised batch with weak and strong views of
    the same unlabelled chips. Both views keep the original chip context.
    Validation, testing and release use the supervised data path.

    Args:
        table: Labelled table with the supervised train, val and test splits.
        unlabeled_table: CSV or Parquet table with the same raster columns.
            Every row is for training. Paths are relative to this table.
        raster_columns: Names of the input rasters in both tables.
        target_column: Labelled target path column.
        split_column: Labelled split column.
        ingestor: Products keyed by raster name, for example
            `{"image": gs.products.Sentinel2L2A(bands=["B04", "B08"])}`.
            Regional prediction uses them to fetch missing rasters. Omit
            for supplied rasters only.
        preprocessing: Shared preparation of both tables and the release.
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
        merge_window: Blend overlapping logits with a Hann window ("hann",
            default) to reduce seams from chip edges. Use "boxcar" for equal
            weights. Other tapers are "triang", "blackman", "hamming", "bartlett", "parzen",
            "bohman", "blackmanharris", "nuttall" and "barthann". The window
            only affects pixels covered by multiple chips.
            Validation, testing and prediction merge logits. Training
            computes loss on individual chips.
        class_map: Name of each class by ID.
        nodata: Target value without a class.
        remap: Labelled target codes mapped to class IDs or nodata.
        augmentations: Kornia transforms for labelled chips and weak views.
        strong_augmentations: Kornia intensity transforms applied to the weak
            view to make the strong view.
        batch_size: Chip count per loader.
        num_workers: Worker count per loader.
        train_dataset_cls: Dataset drawing a labelled crop per row.
        eval_dataset_cls: Dataset tiling inputs for whole-source evaluation.
        color_map: Hex colours by class ID for prediction.
        thresholds: Minimum winning probability for all classes or by class ID.
            Unlisted classes use 0.5. Lower scores yield `nodata`. None keeps
            every valid winner. Logits and probabilities remain available.
    """

    def __init__(
        self,
        table: str,
        *,
        # Table
        unlabeled_table: str,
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
        class_map: dict[int, str],
        nodata: int,
        remap: dict[int, int] | None = None,
        # Training
        augmentations: Sequence[Augmentation] | None = None,
        strong_augmentations: Sequence[Augmentation],
        batch_size: int,
        num_workers: int = 0,
        train_dataset_cls: type[RandomSemSegDataset] = RandomSemSegDataset,
        eval_dataset_cls: type[SemSegDataset] = SemSegDataset,
        # Evaluation and prediction
        color_map: dict[int, str] | None = None,
        thresholds: float | dict[int, float] | None = 0.5,
    ) -> None:
        super().__init__(
            table,
            raster_columns=raster_columns,
            target_column=target_column,
            split_column=split_column,
            remap=remap,
            nodata=nodata,
            class_map=class_map,
            preprocessing=preprocessing,
            preprocessing_outputs=preprocessing_outputs,
            temporal_freq=temporal_freq,
            temporal_size=temporal_size,
            temporal_stride=temporal_stride,
            temporal_keep=temporal_keep,
            temporal_missing=temporal_missing,
            chip_size=chip_size,
            chip_overlap=chip_overlap,
            chip_padding=chip_padding,
            merge_window=merge_window,
            batch_size=batch_size,
            num_workers=num_workers,
            train_dataset_cls=train_dataset_cls,
            eval_dataset_cls=eval_dataset_cls,
            color_map=color_map,
            thresholds=thresholds,
            augmentations=augmentations,
            ingestor=ingestor,
        )
        self.unlabeled_table = unlabeled_table
        self.strong_augmenter = ImageAugmenter(strong_augmentations)
        if not self.strong_augmenter.pipeline.is_intensity_only():
            raise ValueError("Strong augmentations must preserve pixel geometry.")

    def setup(self, stage: str) -> None:
        """Open the labelled splits and, only for fit, the unlabelled imagery."""
        super().setup(stage)
        if stage != "fit":
            return

        rows = gs.open_table(self.unlabeled_table)
        folder = create_upath(self.unlabeled_table).parent
        for column in self.raster_columns:
            rows[column] = [str(folder / path) for path in rows[column]]

        self.unlabeled_dataset = UnlabeledDataset(
            rows.loc[:, self.raster_columns].to_dict("records"),
            self.preprocessor,
            chip_size=self.chip_size,
            context_readers=self.train_dataset.context_readers,
        )

    def train_dataloader(self) -> dict[str, DataLoader]:
        """Pair shuffled loaders. Lightning cycles the shorter one during training."""
        labeled = super().train_dataloader()
        unlabeled = DataLoader(
            self.unlabeled_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            multiprocessing_context="forkserver" if self.num_workers else None,
            persistent_workers=bool(self.num_workers),
        )
        return {"labeled": labeled, "unlabeled": unlabeled}

    def on_after_batch_transfer(self, batch, dataloader_idx):
        if self.trainer is None or not self.trainer.training:
            return batch

        labeled = super().on_after_batch_transfer(batch["labeled"], dataloader_idx)
        pixels, context = batch["unlabeled"]
        views = augment_views(pixels, context, self.augmenter, self.strong_augmenter)
        return {"labeled": labeled, "unlabeled": views}
