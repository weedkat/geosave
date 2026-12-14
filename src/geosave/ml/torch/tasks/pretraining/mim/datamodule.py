"""Prepare unlabelled chips and hide patches of one named pixel input."""

from typing import TYPE_CHECKING, Any, cast

from lightning import LightningDataModule
from torch.utils.data import DataLoader

import geosave as gs
from geosave.geodata.raster.sampling.typing import Chipping, Sampling
from geosave.geodata.utils.storage import create_upath
from geosave.ml.pipeline.ingestion.ingestor import Ingestor
from geosave.ml.pipeline.pipeline import Pipeline
from geosave.ml.pipeline.prediction.torch.dataset import ChipDataset
from geosave.ml.pipeline.prediction.torch.regression import RegressionPredictor
from geosave.ml.pipeline.preprocessing.preprocessor import Preprocessor
from geosave.ml.pipeline.preprocessing.steps.base import Step
from geosave.ml.pipeline.publishing.base import Publisher
from geosave.ml.torch.model.chain.chain import ModelChain
from geosave.ml.torch.tasks.dataset import open_raster_inputs
from geosave.ml.torch.transforms.augmenter import ImageAugmenter
from geosave.ml.torch.transforms.masking import patch_mask

if TYPE_CHECKING:
    from .module import MIMModule


class MIMDataModule(LightningDataModule):
    """Make reconstruction targets from unlabelled images or time series.

    Each row contributes all its temporal samples. Training draws new masks
    after augmentation. Validation and test repeat each chip's mask.
    The released regression pipeline runs on the prepared inputs directly.

    Args:
        table: CSV or Parquet file with input paths relative to the table.
        raster_columns: Columns naming raster inputs.
        variables: Names for reconstructed channels in the same order as the model.
        chipping: Chip size, overlap, padding and merge window.
        batch_size: Chips per batch.
        reconstruct: Prepared model input to mask and reconstruct.
        patch_size: Side of each square patch in pixels.
        mask_ratio: Fraction of patches to hide, rounded to a whole patch count.
        split_column: Column containing train, val or test.
        preprocessing_steps: Input preparation shared with the release.
        sampling: Temporal sampling of each row.
        num_workers: DataLoader worker count.
        augmentations: Training augmentations applied jointly to pixel inputs.
        ingestor: Fetches missing rasters by name during regional prediction.
        publisher: Optional writer for the released reconstructions.
    """

    def __init__(
        self,
        table: str,
        *,
        raster_columns: list[str],
        variables: list[str],
        chipping: Chipping,
        batch_size: int,
        reconstruct: str = "image",
        patch_size: int = 16,
        mask_ratio: float = 0.6,
        split_column: str = "split",
        preprocessing_steps: list[Step] | None = None,
        sampling: Sampling | None = None,
        num_workers: int = 0,
        augmentations: list[dict[str, Any]] | None = None,
        ingestor: Ingestor | None = None,
        publisher: Publisher | None = None,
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

        self.ingestor = ingestor
        self.preprocessor = Preprocessor(preprocessing_steps or [])
        self.predictor = RegressionPredictor(variables, chipping, sampling)
        self.publisher = publisher

    def create_pipeline(self, model: ModelChain) -> Pipeline:
        """Release the reconstruction model without training masks or augmentation."""
        return Pipeline(
            model,
            self.predictor,
            preprocessor=self.preprocessor,
            ingestor=self.ingestor,
            publisher=self.publisher,
        )

    def open_dataset(
        self, raster_paths: list[dict[str, str]], model: ModelChain
    ) -> ChipDataset:
        """Open one split and cut all its temporal samples into unlabelled chips."""
        samples = []
        for paths in raster_paths:
            inputs = open_raster_inputs(
                paths, model.pixel_inputs, self.ingestor, self.preprocessor
            )
            samples.extend(self.predictor.sample(inputs))

        if raster_paths and not samples:
            raise ValueError(
                f"no temporal samples in {self.table!r}. Check sampling settings."
            )

        chipper = self.predictor.create_chipper(samples)
        return ChipDataset(chipper, model.pixel_inputs, model.context_inputs)

    def setup(self, stage: str) -> None:
        """Open the training and validation splits for fit, or one evaluation split."""
        module = cast("MIMModule", getattr(self.trainer, "lightning_module"))
        model = module.model
        if self.reconstruct not in model.pixel_inputs:
            raise ValueError(
                f"reconstruct must name a pixel input from {model.pixel_inputs}, "
                f"got {self.reconstruct!r}"
            )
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
        if target.shape[1] != len(self.predictor.variables):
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
