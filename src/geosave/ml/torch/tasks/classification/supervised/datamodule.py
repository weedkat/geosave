"""Read labelled images and release the classifier with its input preparation."""

from typing import TYPE_CHECKING, Any, cast

from lightning import LightningDataModule
from torch.utils.data import DataLoader

import geosave as gs
from geosave.geodata.raster.sampling.typing import Sampling
from geosave.geodata.utils.storage import create_upath
from geosave.ml.pipeline.ingestion.ingestor import Ingestor
from geosave.ml.pipeline.pipeline import Pipeline
from geosave.ml.pipeline.prediction.torch.classification import ClassificationPredictor
from geosave.ml.pipeline.preprocessing.preprocessor import Preprocessor
from geosave.ml.pipeline.preprocessing.steps.base import Step
from geosave.ml.pipeline.publishing.base import Publisher
from geosave.ml.torch.model.chain.chain import ModelChain
from geosave.ml.torch.transforms.augmenter import ImageAugmenter

from .dataset import ClassificationDataset

if TYPE_CHECKING:
    from .module import ClassificationModule


class ClassificationDataModule(LightningDataModule):
    """Pair whole images with integer class IDs and build the released pipeline.

    Each row holds one temporal sample. Prepare images at the intended model
    size before batching. Spatial augmentation applies to training imagery
    only. The class ID describes the full sample.

    Args:
        table: CSV or Parquet table. Image paths are relative to the table.
        raster_columns: Names of the input raster columns.
        target_column: Column containing an integer class ID for each row.
        split_column: Column containing train, val or test.
        class_map: Consecutive IDs from zero mapped to class names.
        preprocessing_steps: Input preparation shared with the release.
        sampling: Temporal sampling of each row and released input.
        batch_size: Whole samples per batch.
        num_workers: DataLoader worker count. Zero loads in the main process.
        augmentations: Training augmentations shared across image inputs.
        ingestor: Fetches missing rasters by name during regional prediction.
        publisher: Optional writer for whole-sample classification results.
    """

    def __init__(
        self,
        table: str,
        *,
        raster_columns: list[str],
        target_column: str = "target",
        split_column: str = "split",
        class_map: dict[int, str],
        preprocessing_steps: list[Step] | None = None,
        sampling: Sampling | None = None,
        batch_size: int,
        num_workers: int = 0,
        augmentations: list[dict[str, Any]] | None = None,
        ingestor: Ingestor | None = None,
        publisher: Publisher | None = None,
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

        self.ingestor = ingestor
        self.preprocessor = Preprocessor(preprocessing_steps or [])
        self.predictor = ClassificationPredictor(class_map, sampling)
        self.publisher = publisher

    def create_pipeline(self, model: ModelChain) -> Pipeline:
        """Build a classifier release without opening any training files."""
        return Pipeline(
            model,
            self.predictor,
            preprocessor=self.preprocessor,
            ingestor=self.ingestor,
            publisher=self.publisher,
        )

    def setup(self, stage: str) -> None:
        """Open train and val for fit, or the requested evaluation split."""
        module = cast("ClassificationModule", getattr(self.trainer, "lightning_module"))
        if module.num_classes != len(self.predictor.class_map):
            raise ValueError(
                f"module num_classes={module.num_classes} differs from "
                f"the {len(self.predictor.class_map)} classes in class_map"
            )

        rows = gs.open_table(self.table)
        splits = rows[self.split_column]
        unknown = set(splits) - {"train", "val", "test"}
        if unknown:
            raise ValueError(f"unknown splits {sorted(unknown)} in {self.table!r}")

        folder = create_upath(self.table).parent
        for column in self.raster_columns:
            rows[column] = [str(folder / path) for path in rows[column]]

        model = module.model
        if stage == "fit":
            train = rows.loc[splits == "train"]
            if train.empty:
                raise ValueError(f"no rows for split 'train' in {self.table!r}")

            self.train_dataset = ClassificationDataset(
                train[self.raster_columns].to_dict("records"),
                train[self.target_column].tolist(),
                preprocessor=self.preprocessor,
                predictor=self.predictor,
                pixel_inputs=model.pixel_inputs,
                context_inputs=model.context_inputs,
                ingestor=self.ingestor,
            )

        if stage in ("fit", "validate"):
            val = rows.loc[splits == "val"]
            if stage == "validate" and val.empty:
                raise ValueError(f"no rows for split 'val' in {self.table!r}")

            self.val_dataset = ClassificationDataset(
                val[self.raster_columns].to_dict("records"),
                val[self.target_column].tolist(),
                preprocessor=self.preprocessor,
                predictor=self.predictor,
                pixel_inputs=model.pixel_inputs,
                context_inputs=model.context_inputs,
                ingestor=self.ingestor,
            )

        if stage == "test":
            test = rows.loc[splits == "test"]
            if test.empty:
                raise ValueError(f"no rows for split 'test' in {self.table!r}")

            self.test_dataset = ClassificationDataset(
                test[self.raster_columns].to_dict("records"),
                test[self.target_column].tolist(),
                preprocessor=self.preprocessor,
                predictor=self.predictor,
                pixel_inputs=model.pixel_inputs,
                context_inputs=model.context_inputs,
                ingestor=self.ingestor,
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

        pixels, context, target = batch
        images = self.augmenter(*pixels.values(), data_keys=["input" for _ in pixels])
        return dict(zip(pixels, images, strict=True)), context, target
