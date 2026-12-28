"""Open segmentation rasters and targets from a table, feed them to training and evaluation, and build the release."""

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

from lightning import LightningDataModule
from lightning.pytorch.utilities.types import TRAIN_DATALOADERS
from torch.utils.data import DataLoader
from upath import UPath

import geosave as gs
from geosave.geodata.io.storage import create_upath
from geosave.ml.pipeline.preprocessing.raster.base import RasterStep
from geosave.ml.torch.models.module import Module
from geosave.ml.torch.pipelines.segmentation import SegmentationPipeline
from geosave.ml.torch.transforms.augmenter import Augmentation, DataKey, ImageAugmenter
from geosave.typing import Freq, MergeWindow, Padding

from .dataset import SemSegDataset

SPLITS = ("train", "val", "test")

if TYPE_CHECKING:
    from .module import SemSegModule


class SemSegDataModule(LightningDataModule):
    """Serve a table's splits and prepare the data stages shared with prediction.

    ```text
    in        table: one row per supervised example, one column per source raster, then target and split
    setup     train_dataset, val_dataset, test_dataset: random training crops and complete evaluation rows
    loaders   one DataLoader per split's dataset; training shuffles the rows
    release   AutoPipeline.from_training(module, data) combines the trained model and data stages
    ```

    | column | value |
    | --- | --- |
    | each of `raster_columns` | the named raster file, relative to the table, such as `image` |
    | `target_column` | one two-dimensional integer band on the prepared inputs' grid, by path relative to the table |
    | `split_column` | "train", "val" or "test" |

    Each row supplies one prepared image or series with one target.
    Training draws one in-bounds crop per access. Validation and testing
    load complete rows, tile them on the model device and score each target once.

    The LightningModule's `num_classes` and `nodata` must match the class
    count and `nodata` here.

    Args:
        table: Path or URL of a CSV or Parquet table with one row per supervised
            example. File paths are relative to the table. Use a string because
            jsonargparse reads an existing file's contents into a path-typed argument.
        raster_columns: Columns of raster file paths. Each column name becomes
            a key in the raster mapping, such as `image` or `scl`. Without
            preprocessing, each key names a model input.
        target_column: Column of target files.
        split_column: Column naming each row's split: "train", "val" or "test".
        preprocessing: Prepare each row and reuse the same recipe for prediction.
            The model selects raster inputs by name before cropping.
        temporal_freq: Prediction calendar bucket frequency, daily ("D") by default.
            Use "MS" for calendar months. Each training and evaluation row
            already supplies one complete window.
        temporal_size: Consecutive buckets per group (default 1). Set to 3 with
            `temporal_freq="MS"` for a three-month window.
        temporal_stride: Buckets between window starts. Defaults to 1.
        temporal_keep: Which observation to keep per raster in each bucket,
            "first" or "last" (default).
        temporal_missing: If any time series lacks an observation in a bucket,
            skip the window ("skip", default) or raise an error ("raise").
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
        class_map: Consecutive IDs starting at zero mapped to class names,
            one per logit band, e.g. `{0: "land", 1: "water"}`.
        nodata: Value for pixels without a class in targets and predictions.
            The loss and metrics skip these target pixels. Every training
            batch must retain at least one labelled pixel after augmentation.
        remap: Map stored target codes to class IDs or `nodata`. For example,
            `{0: 255, 1: 0, 2: 1}` ignores code 0 when `nodata=255` and
            trains on codes 1 and 2. Omit for targets already using class IDs.
        augmentations: Training-only Kornia transforms, for example
            `[K.RandomHorizontalFlip(p=0.5)]`. Spatial
            transforms move all images and the target together.
        batch_size: Training crops per batch or maximum chips per evaluation
            forward pass. Each evaluation loader yields one complete row at a time.
        dataset_cls: Dataset for labelled rows. Training supplies a crop size.
            Validation and testing load complete rows.
        num_workers: DataLoader worker processes; 0 loads in the main process.
        color_map: Class value to hex colour; None leaves colours to the palette.
        thresholds: Minimum winning probability for all classes or by class ID.
            Unlisted classes use 0.5. Lower scores yield `nodata`. None keeps
            every valid winner. Logits and probabilities remain available.

    Attributes:
        preprocessing: Ordered steps shared with prediction.

    Examples:
        >>> data = SemSegDataModule(
        ...     "tiles.parquet",
        ...     raster_columns=["image"],
        ...     class_map={0: "land", 1: "water"},
        ...     nodata=255,
        ...     chip_size=256,
        ...     chip_overlap=0.25,
        ...     merge_window="hann",
        ...     batch_size=8,
        ... )
    """

    def __init__(
        self,
        table: str | Path | UPath,
        *,
        # Table
        raster_columns: list[str],
        target_column: str = "target",
        split_column: str = "split",
        # Input preparation
        preprocessing: Sequence[RasterStep] | None = None,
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
        batch_size: int,
        num_workers: int = 0,
        dataset_cls: type[SemSegDataset] = SemSegDataset,
        # Evaluation and prediction
        color_map: dict[int, str] | None = None,
        thresholds: float | dict[int, float] | None = 0.5,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.dataset_cls = dataset_cls
        self.chip_size = chip_size
        self.chip_overlap = chip_overlap
        self.chip_padding: Padding = chip_padding
        self.merge_window: MergeWindow = merge_window
        self.class_map = class_map

        self.table = table
        self.raster_columns = raster_columns
        self.target_column = target_column
        self.split_column = split_column
        self.remap = remap
        self.nodata = nodata

        self.preprocessing = list(preprocessing or [])

        if not class_map:
            raise ValueError("class_map must contain at least one class")
        if set(class_map) != set(range(len(class_map))):
            raise ValueError(
                "class_map keys must be consecutive class values starting at 0"
            )

        if nodata in class_map:
            raise ValueError(f"nodata {nodata} is a class value of class_map")

        self.temporal_freq = temporal_freq
        self.temporal_size = temporal_size
        self.temporal_stride = temporal_stride
        self.temporal_keep: Literal["first", "last"] = temporal_keep
        self.temporal_missing: Literal["skip", "raise"] = temporal_missing
        self.color_map = color_map
        self.thresholds = thresholds

        if remap is not None:
            if not remap:
                raise ValueError("remap must contain target codes or be None")
            for key, value in remap.items():
                if value not in class_map and value != nodata:
                    raise ValueError(
                        f"remap assigns target id {key} to unknown class ID {value}"
                    )

        self.batch_size = batch_size
        self.num_workers = num_workers
        # A pixel a spatial augmentation invents has no class.
        self.augmenter = ImageAugmenter(augmentations or [], mask_fill=nodata)

    def setup(self, stage: str) -> None:
        """Open the table and build the datasets of the splits `stage` runs.

        Args:
            stage: "fit" builds the train and val datasets; "validate" the val
                dataset; "test" the test dataset.
        """
        module = cast("SemSegModule", getattr(self.trainer, "lightning_module"))
        if module.num_classes != len(self.class_map):
            raise ValueError(
                f"module num_classes={module.num_classes} differs from "
                f"the {len(self.class_map)} classes in class_map"
            )
        if module.nodata != self.nodata:
            raise ValueError(
                f"module nodata={module.nodata} differs from data nodata={self.nodata}"
            )

        rows = gs.open_table(self.table)

        # A split outside SPLITS would drop its rows silently.
        splits = rows[self.split_column]
        unknown = set(splits) - set(SPLITS)
        if unknown:
            raise ValueError(f"splits {sorted(unknown)} are none of {list(SPLITS)}")

        # File paths in the table are relative to it.
        folder = create_upath(self.table).parent
        for column in [*self.raster_columns, self.target_column]:
            rows[column] = [str(folder / path) for path in rows[column]]

        raster_keys = module.model.required_in_keys

        if stage == "fit":
            train = rows.loc[splits == "train"]
            if train.empty:
                raise ValueError(f"no rows for split 'train' in {self.table!r}")

            self.train_dataset = self.dataset_cls(
                train[self.raster_columns].to_dict("records"),
                train[self.target_column].tolist(),
                preprocessing=self.preprocessing,
                raster_keys=raster_keys,
                crop_size=self.chip_size,
                remap=self.remap,
                nodata=self.nodata,
            )

        if stage in ("fit", "validate"):
            val = rows.loc[splits == "val"]
            if stage == "validate" and val.empty:
                raise ValueError(f"no rows for split 'val' in {self.table!r}")

            self.val_dataset = self.dataset_cls(
                val[self.raster_columns].to_dict("records"),
                val[self.target_column].tolist(),
                preprocessing=self.preprocessing,
                raster_keys=raster_keys,
                remap=self.remap,
                nodata=self.nodata,
            )

        if stage == "test":
            test = rows.loc[splits == "test"]
            if test.empty:
                raise ValueError(f"no rows for split 'test' in {self.table!r}")

            self.test_dataset = self.dataset_cls(
                test[self.raster_columns].to_dict("records"),
                test[self.target_column].tolist(),
                preprocessing=self.preprocessing,
                raster_keys=raster_keys,
                remap=self.remap,
                nodata=self.nodata,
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

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=1,
            num_workers=self.num_workers,
            multiprocessing_context="forkserver" if self.num_workers else None,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            batch_size=1,
            num_workers=self.num_workers,
            multiprocessing_context="forkserver" if self.num_workers else None,
        )

    def on_after_batch_transfer(self, batch, dataloader_idx):
        if self.trainer is None or not self.trainer.training:
            return batch

        images, target = batch
        data_keys: list[DataKey] = ["input" for _ in images.keys()]
        data_keys.append("mask")

        *augmented_tensors, target = self.augmenter(
            *(image.tensor for image in images.values()), target, data_keys=data_keys
        )

        if (target == self.nodata).all():
            raise ValueError(
                "Training batch has no labelled "
                "pixels after augmentation. Check the targets, remap and augmentations."
            )

        augmented = {
            name: image.replace(tensor=values)
            for (name, image), values in zip(
                images.items(), augmented_tensors, strict=True
            )
        }
        return images.replace(augmented), target

    def create_pipeline(self, model: Module) -> SegmentationPipeline:
        """Build a pipeline for supplied rasters using the training preprocessing."""
        return SegmentationPipeline(
            model,
            source_keys=list(self.raster_columns),
            preprocessing=self.preprocessing,
            class_map=self.class_map,
            temporal_freq=self.temporal_freq,
            temporal_size=self.temporal_size,
            temporal_stride=self.temporal_stride,
            temporal_keep=self.temporal_keep,
            temporal_missing=self.temporal_missing,
            chip_size=self.chip_size,
            chip_overlap=self.chip_overlap,
            chip_padding=self.chip_padding,
            merge_window=self.merge_window,
            nodata=self.nodata,
            color_map=self.color_map,
            thresholds=self.thresholds,
        )
