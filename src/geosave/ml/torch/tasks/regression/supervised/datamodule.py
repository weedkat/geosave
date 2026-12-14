"""Prepare regression splits and build a prediction pipeline for the trained model."""

from typing import TYPE_CHECKING, Any, cast

import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader

import geosave as gs
from geosave.geodata.raster.sampling.typing import Chipping, Sampling
from geosave.geodata.utils.storage import create_upath
from geosave.ml.pipeline.ingestion.ingestor import Ingestor
from geosave.ml.pipeline.pipeline import Pipeline
from geosave.ml.pipeline.prediction.torch.regression import RegressionPredictor
from geosave.ml.pipeline.preprocessing.preprocessor import Preprocessor
from geosave.ml.pipeline.preprocessing.steps.base import Step
from geosave.ml.pipeline.publishing.base import Publisher
from geosave.ml.torch.model.chain.chain import ModelChain
from geosave.ml.torch.transforms.augmenter import DataKey, ImageAugmenter

from .dataset import RegressionDataset

if TYPE_CHECKING:
    from .module import RegressionModule


class RegressionDataModule(LightningDataModule):
    """Train on measurements from named raster bands and release the same variables.

    Each row pairs one temporal sample with one target file. Inputs follow
    the release's preparation and sampling. Target bands are decoded into
    physical values and selected in `variables` order.

    Args:
        table: CSV or Parquet file. Raster paths are relative to this table.
        raster_columns: Names of input raster columns.
        target_column: Column containing the path to the target file.
        split_column: Column containing train, val or test.
        variables: Target band names in the model's output order.
        units: Optional output unit per variable, in the same order. Units
            describe the decoded values without converting them.
        preprocessing_steps: Input preparation shared with the release.
        chipping: Chip size, overlap, edge policy and merge window.
        sampling: Temporal sampling of each row.
        batch_size: Chips per batch.
        num_workers: DataLoader worker count. Zero loads in the main process.
        augmentations: Training augmentations applied jointly to inputs and
            targets. Photometric changes affect only the inputs.
        invalid_mask: Optional boolean invalidity raster for masking released estimates.
        ingestor: Fetches missing rasters by name during regional prediction.
        publisher: Optional writer for the release's predictions.
    """

    def __init__(
        self,
        table: str,
        *,
        raster_columns: list[str],
        target_column: str = "target",
        split_column: str = "split",
        variables: list[str],
        units: list[str] | None = None,
        preprocessing_steps: list[Step] | None = None,
        chipping: Chipping,
        sampling: Sampling | None = None,
        batch_size: int,
        num_workers: int = 0,
        augmentations: list[dict[str, Any]] | None = None,
        invalid_mask: str | None = None,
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
        self.predictor = RegressionPredictor(
            variables, chipping, sampling, units=units, invalid_mask=invalid_mask
        )
        self.publisher = publisher

    def create_pipeline(self, model: ModelChain) -> Pipeline:
        """Build the release around a trained model without opening training data."""
        return Pipeline(
            model,
            self.predictor,
            preprocessor=self.preprocessor,
            ingestor=self.ingestor,
            publisher=self.publisher,
        )

    def setup(self, stage: str) -> None:
        """Open train and val for fit, or the requested evaluation split."""
        module = cast("RegressionModule", getattr(self.trainer, "lightning_module"))
        if module.variables != self.predictor.variables:
            raise ValueError(
                f"model variables {module.variables} must match data variables "
                f"{self.predictor.variables} in the same order"
            )

        rows = gs.open_table(self.table)
        splits = rows[self.split_column]
        unknown = set(splits) - {"train", "val", "test"}
        if unknown:
            raise ValueError(f"unknown splits {sorted(unknown)} in {self.table!r}")

        folder = create_upath(self.table).parent
        for column in [*self.raster_columns, self.target_column]:
            rows[column] = [str(folder / path) for path in rows[column]]

        model = module.model
        if stage == "fit":
            train = rows.loc[splits == "train"]
            if train.empty:
                raise ValueError(f"no rows for split 'train' in {self.table!r}")

            self.train_dataset = RegressionDataset(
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

            self.val_dataset = RegressionDataset(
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

            self.test_dataset = RegressionDataset(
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
        if self.trainer is None or not self.trainer.training:
            return batch

        pixels, context, target, indices = batch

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
                f"Training batch for chips {indices.tolist()} has no finite target "
                "values after augmentation. Check the targets and augmentations."
            )

        return pixels, context, target, indices
