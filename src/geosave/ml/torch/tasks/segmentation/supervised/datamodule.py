"""Open segmentation rasters and targets from a table, feed them to training and evaluation, and build the release."""

from typing import TYPE_CHECKING, Any, cast

from lightning import LightningDataModule
from lightning.pytorch.utilities.types import TRAIN_DATALOADERS
from torch.utils.data import DataLoader

import geosave as gs
from geosave.geodata.raster.sampling.typing import Chipping, Sampling
from geosave.geodata.utils.storage import create_upath
from geosave.ml.pipeline.ingestion.ingestor import Ingestor
from geosave.ml.pipeline.pipeline import Pipeline
from geosave.ml.pipeline.prediction.torch.segmentation import SegmentationPredictor
from geosave.ml.pipeline.preprocessing.preprocessor import Preprocessor
from geosave.ml.pipeline.preprocessing.steps.base import Step
from geosave.ml.pipeline.publishing.base import Publisher
from geosave.ml.torch.model.chain.chain import ModelChain
from geosave.ml.torch.transforms.augmenter import DataKey, ImageAugmenter

from .dataset import SemSegDataset

SPLITS = ("train", "val", "test")

if TYPE_CHECKING:
    from .module import SemSegModule


class SemSegDataModule(LightningDataModule):
    """Serve a table's splits for training and evaluation; build the release around a model.

    ```text
    in        table: one row per supervised example, one column per source raster, then target and split
    setup     train_dataset, val_dataset, test_dataset: each split's chips, as SemSegDataset cuts them
    loaders   one DataLoader per split's dataset; training shuffles the chips
    release   create_pipeline(model): the model, ingestor, preprocessor, predictor and publisher
    ```

    | column | value |
    | --- | --- |
    | each of `raster_columns` | the named raster file, relative to the table, such as `image` |
    | `target_column` | one two-dimensional integer band on the prepared inputs' grid, by path relative to the table |
    | `split_column` | "train", "val" or "test" |

    Each row pairs one temporal sample with one target. The sample may
    include several sensors and observations. Its chips stay in the row's split.

    The DataModule holds everything about rasters: the table, how
    targets become class IDs, the preprocessing, how the release chips,
    samples and postprocesses, and the release's ingestor and publisher.
    The LightningModule uses the predictor's merger for validation and
    test. Its `num_classes` and `nodata` must match `class_map` and
    `nodata` here.

    Args:
        table: Path or URL of a CSV or Parquet table with one row per supervised
            example. File paths are relative to the table. Use a string because
            jsonargparse reads an existing file's contents into a path-typed argument.
        raster_columns: Columns of raster file paths. Each column name becomes
            a key in the raster mapping, such as `image` or `scl`. Without
            ingestion or preprocessing, each key names a model input.
        target_column: Column of target files.
        split_column: Column naming each row's split: "train", "val" or "test".
        remap: Every target flag value mapped to its class ID, or to `nodata`;
            None when targets already hold class IDs and `nodata`.
        nodata: Value for pixels without a class in targets and predictions.
            The loss and metrics skip these target pixels. Every training
            batch must retain at least one labelled pixel after augmentation.
        class_map: Class value to name, one per logit band.
        preprocessing_steps: Ordered steps applied after ingestion to each
            row and reused by the released pipeline. Omit them when rasters
            already hold model inputs. Chips reach the model as float32
            before the Trainer applies its configured precision.
        chipping: Chip size, overlap, padding and merge window, for
            training, evaluation and the release. Constant padding is
            refused: it would give padded target pixels a class.
        sampling: Temporal buckets and frames per sample. Each row must yield
            exactly one sample after preprocessing. The released pipeline can
            predict several samples. None keeps `Sampling`'s defaults.
        batch_size: Chips per batch.
        num_workers: DataLoader worker processes; 0 loads in the main process.
        color_map: Class value to hex colour; None leaves colours to the palette.
        thresholds: Class value to the minimum probability the release keeps
            it at; None keeps every most probable class.
        invalid_mask: Name of a boolean raster. The predictor assigns nodata
            where every selected observation is flagged. The training loss
            still uses the target’s nodata code.
        augmentations: Kornia augmentations by `name` and `init_args`, run on
            the training batch's pixels and target together; None runs none.
        ingestor: Fetches missing rasters by name during regional prediction.
            The release reuses it for supplied rasters or loads the configured
            products for a region. None passes supplied rasters through.
        publisher: Writer of the released pipeline's predictions; None when unused.

    Attributes:
        preprocessor: The release's preprocessor.
        predictor: The release's predictor, built from the classes, chipping and sampling.

    Examples:
        # LightningCLI YAML:
        data:
          class_path: geosave.ml.torch.tasks.segmentation.supervised.SemSegDataModule
          init_args:
            table: data/table.csv
            raster_columns: [image]
            remap: {0: 255, 1: 0, 2: 1}
            nodata: 255
            class_map: {0: background, 1: target}
            ingestor:
              products:
                image:
                  class_path: geosave.geodata.products.Sentinel2L2A
                  init_args: {bands: [B02, B03, B04, B08]}
            preprocessing_steps:
              - {class_path: SelectBands, init_args: {targets: [image], bands: [B02, B03, B04, B08]}}
              - {class_path: MaskAndScale, init_args: {targets: [image]}}
              - {class_path: Stack, init_args: {inputs: [image], output: image, dtype: float32}}
            chipping: {size: 224, overlap: 0.25, window: hann}
            batch_size: 16
            num_workers: 4

        # Rasters already model inputs, targets already class IDs:
        data:
          class_path: geosave.ml.torch.tasks.segmentation.supervised.SemSegDataModule
          init_args:
            table: data/table.csv
            raster_columns: [image]
            nodata: 255
            class_map: {0: background, 1: target}
            chipping: {size: 224}
            batch_size: 16
    """

    def __init__(
        self,
        table: str,
        *,
        # Table columns
        raster_columns: list[str],
        target_column: str = "target",
        split_column: str = "split",
        # Target classes
        remap: dict[int, int] | None = None,
        nodata: int,
        class_map: dict[int, str],
        # Model inputs, as the release prepares, chips and samples them
        preprocessing_steps: list[Step] | None = None,
        chipping: Chipping,
        sampling: Sampling | None = None,
        # Batches
        batch_size: int,
        num_workers: int = 0,
        augmentations: list[dict[str, Any]] | None = None,
        # Release postprocessing
        color_map: dict[int, str] | None = None,
        thresholds: dict[int, float] | None = None,
        invalid_mask: str | None = None,
        # Release stages
        ingestor: Ingestor | None = None,
        publisher: Publisher | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.table = table
        self.raster_columns = raster_columns
        self.target_column = target_column
        self.split_column = split_column
        self.remap = remap
        self.nodata = nodata
        self.preprocessor = Preprocessor(preprocessing_steps or [])
        self.predictor = SegmentationPredictor(
            class_map,
            chipping,
            sampling,
            nodata=nodata,
            color_map=color_map,
            thresholds=thresholds,
            invalid_mask=invalid_mask,
        )

        if remap is not None:
            if not remap:
                raise ValueError("remap must contain target codes or be None")
            for code, value in remap.items():
                if value not in class_map and value != nodata:
                    raise ValueError(
                        f"remap assigns target code {code} to unknown class ID {value}"
                    )

        self.batch_size = batch_size
        self.num_workers = num_workers
        # A pixel a spatial augmentation invents has no class.
        self.augmenter = ImageAugmenter(augmentations or [], mask_fill=nodata)
        self.ingestor = ingestor
        self.publisher = publisher

    def create_pipeline(self, model: ModelChain) -> Pipeline:
        """Return the release: `model` with these data stages around it.

        Examples:
            >>> data.create_pipeline(module.model).push_to_hub("org/landcover-s2")
        """
        return Pipeline(
            model,
            self.predictor,
            preprocessor=self.preprocessor,
            ingestor=self.ingestor,
            publisher=self.publisher,
        )

    def setup(self, stage: str) -> None:
        """Open the table and build the datasets of the splits `stage` runs.

        Args:
            stage: "fit" builds the train and val datasets; "validate" the val
                dataset; "test" the test dataset.
        """
        module = cast("SemSegModule", getattr(self.trainer, "lightning_module"))
        if module.num_classes != len(self.predictor.class_map):
            raise ValueError(
                f"module num_classes={module.num_classes} differs from "
                f"the {len(self.predictor.class_map)} classes in class_map"
            )
        if module.nodata != self.nodata:
            raise ValueError(
                f"module nodata={module.nodata} differs from data nodata={self.nodata}"
            )

        rows = gs.open_table(self.table)

        # A split outside SPLITS would drop its rows silently.
        unknown = set(rows[self.split_column]) - set(SPLITS)
        if unknown:
            raise ValueError(f"splits {sorted(unknown)} are none of {list(SPLITS)}")

        # File paths in the table are relative to it.
        folder = create_upath(self.table).parent
        for column in [*self.raster_columns, self.target_column]:
            rows[column] = [str(folder / path) for path in rows[column]]

        splits = rows[self.split_column]
        model = module.model

        if stage == "fit":
            train = rows.loc[splits == "train"]
            if train.empty:
                raise ValueError(f"no rows for split 'train' in {self.table!r}")

            self.train_dataset = SemSegDataset(
                train[self.raster_columns].to_dict("records"),
                train[self.target_column].tolist(),
                preprocessor=self.preprocessor,
                remap=self.remap,
                predictor=self.predictor,
                pixel_inputs=model.pixel_inputs,
                context_inputs=model.context_inputs,
                ingestor=self.ingestor,
            )

        if stage in ("fit", "validate"):
            val = rows.loc[splits == "val"]
            if stage == "validate" and val.empty:
                raise ValueError(f"no rows for split 'val' in {self.table!r}")

            self.val_dataset = SemSegDataset(
                val[self.raster_columns].to_dict("records"),
                val[self.target_column].tolist(),
                preprocessor=self.preprocessor,
                remap=self.remap,
                predictor=self.predictor,
                pixel_inputs=model.pixel_inputs,
                context_inputs=model.context_inputs,
                ingestor=self.ingestor,
            )

        if stage == "test":
            test = rows.loc[splits == "test"]
            if test.empty:
                raise ValueError(f"no rows for split 'test' in {self.table!r}")

            self.test_dataset = SemSegDataset(
                test[self.raster_columns].to_dict("records"),
                test[self.target_column].tolist(),
                preprocessor=self.preprocessor,
                remap=self.remap,
                predictor=self.predictor,
                pixel_inputs=model.pixel_inputs,
                context_inputs=model.context_inputs,
                ingestor=self.ingestor,
            )

    # A forked worker inherits open rasters and reader threads it cannot use.
    def train_dataloader(self) -> TRAIN_DATALOADERS:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            multiprocessing_context="forkserver" if self.num_workers else None,
            persistent_workers=bool(self.num_workers),
        )

    # Evaluation keeps chip order, so each raster's chips arrive together and it merges early.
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

        pixels, context, target, chip_indexes = batch

        # Kornia data keys: each input's pixels are "input", the target is "mask".
        data_keys: list[DataKey] = ["input" for _ in pixels]
        data_keys.append("mask")

        *raster_pixels, target = self.augmenter(
            *pixels.values(), target, data_keys=data_keys
        )

        if (target == self.nodata).all():
            raise ValueError(
                f"Training batch for chips {chip_indexes.tolist()} has no labelled "
                "pixels after augmentation. Check the targets, remap and augmentations."
            )

        augmented_pixels = dict(zip(pixels, raster_pixels, strict=True))
        return augmented_pixels, context, target, chip_indexes
