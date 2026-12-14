"""Pair labelled segmentation chips with two views of unlabelled chips."""

from typing import Any

from torch.utils.data import DataLoader

import geosave as gs
from geosave.geodata.raster.sampling.typing import Chipping, Sampling
from geosave.geodata.utils.storage import create_upath
from geosave.ml.pipeline.ingestion.ingestor import Ingestor
from geosave.ml.pipeline.prediction.torch.dataset import ChipDataset
from geosave.ml.pipeline.preprocessing.steps.base import Step
from geosave.ml.pipeline.publishing.base import Publisher
from geosave.ml.torch.tasks.dataset import open_raster_inputs
from geosave.ml.torch.tasks.segmentation.supervised.datamodule import (
    SemSegDataModule as SupervisedSemSegDataModule,
)
from geosave.ml.torch.transforms.augmenter import ImageAugmenter
from geosave.ml.torch.transforms.views import augment_views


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
        strong_augmentations: Photometric augmentations applied to the weak
            view to make the strong view.
        target_column: Labelled target path column.
        split_column: Labelled split column.
        remap: Labelled target codes mapped to class IDs or nodata.
        nodata: Target value without a class.
        class_map: Name of each class by ID.
        preprocessing_steps: Shared preparation of both tables and the release.
        chipping: Chip size, overlap, padding and merge window.
        sampling: Temporal sampling of each row.
        batch_size: Chip count per loader.
        num_workers: Worker count per loader.
        color_map: Hex colours by class ID for prediction.
        thresholds: Class confidence thresholds for prediction.
        invalid_mask: Optional boolean invalidity raster for prediction.
        augmentations: Augmentations for labelled chips and weak views.
        ingestor: Fetches missing rasters by name during regional prediction.
        publisher: Optional writer for the release's predictions.
    """

    def __init__(
        self,
        table: str,
        *,
        unlabeled_table: str,
        raster_columns: list[str],
        strong_augmentations: list[dict[str, Any]],
        target_column: str = "target",
        split_column: str = "split",
        remap: dict[int, int] | None = None,
        nodata: int,
        class_map: dict[int, str],
        preprocessing_steps: list[Step] | None = None,
        chipping: Chipping,
        sampling: Sampling | None = None,
        batch_size: int,
        num_workers: int = 0,
        color_map: dict[int, str] | None = None,
        thresholds: dict[int, float] | None = None,
        invalid_mask: str | None = None,
        augmentations: list[dict[str, Any]] | None = None,
        ingestor: Ingestor | None = None,
        publisher: Publisher | None = None,
    ) -> None:
        super().__init__(
            table,
            raster_columns=raster_columns,
            target_column=target_column,
            split_column=split_column,
            remap=remap,
            nodata=nodata,
            class_map=class_map,
            preprocessing_steps=preprocessing_steps,
            chipping=chipping,
            sampling=sampling,
            batch_size=batch_size,
            num_workers=num_workers,
            color_map=color_map,
            thresholds=thresholds,
            invalid_mask=invalid_mask,
            augmentations=augmentations,
            ingestor=ingestor,
            publisher=publisher,
        )
        self.unlabeled_table = unlabeled_table
        self.strong_augmenter = ImageAugmenter(strong_augmentations, photometric=True)

    def setup(self, stage: str) -> None:
        """Open the labelled splits and, only for fit, the unlabelled imagery."""
        super().setup(stage)
        if stage != "fit":
            return

        rows = gs.open_table(self.unlabeled_table)
        folder = create_upath(self.unlabeled_table).parent
        pixel_inputs = self.train_dataset.pixel_inputs

        samples = []
        for row in rows.to_dict("records"):
            paths = {name: str(folder / row[name]) for name in self.raster_columns}
            inputs = open_raster_inputs(
                paths, pixel_inputs, self.ingestor, self.preprocessor
            )
            samples.extend(self.predictor.sample(inputs))

        if not samples:
            raise ValueError(f"no unlabelled samples in {self.unlabeled_table!r}")

        chipper = self.predictor.create_chipper(samples)
        self.unlabeled_dataset = ChipDataset(
            chipper, pixel_inputs, self.train_dataset.context_inputs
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
        pixels, context, _ = batch["unlabeled"]
        views = augment_views(pixels, context, self.augmenter, self.strong_augmenter)
        return {"labeled": labeled, "unlabeled": views}
