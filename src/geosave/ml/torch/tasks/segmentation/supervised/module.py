"""Supervised segmentation: per-pixel class logits trained on chips and their targets."""

from collections.abc import Callable
from itertools import batched
from typing import TYPE_CHECKING, Any, cast

import torch
from lightning import LightningModule
from lightning.pytorch.cli import LRSchedulerCallable, OptimizerCallable
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from tensordict import TensorDict
from torch import nn

from geosave.geodata.raster.torch.geotensor import GeoTensor
from geosave.geodata.raster.torch.transforms.chips import (
    TensorChipper,
)
from geosave.geodata.raster.torch.transforms.merge import TensorMerger
from geosave.ml.torch.metrics.segmentation import (
    SegmentationMetric,
    SegmentationMetrics,
)
from geosave.ml.torch.models.module import Module
from geosave.ml.torch.optim.param_groups import group_parameters

if TYPE_CHECKING:
    from .datamodule import SemSegDataModule


class SemSegModule(LightningModule):
    """Train a segmentation model on chips of class IDs: tensors in, logits, loss and metrics out.

    ```text
    training_step     in   (named GeoTensor crops, target class IDs)
                      out  loss = criterion(model(...), target)
    validation_step   in   (named GeoTensor sources, target class IDs)
                      out  merge chip logits and score each whole source once
    test              alike, on the test tiles
    ```

    Each training batch must contain at least one labelled pixel.
    Evaluation keeps one complete source and its merged logits on the model device.

    Args:
        model: A `Module` consuming named GeoTensors.
            Keep third-party networks inside a `Module`.
        num_classes: Logit bands, one per class of the DataModule's `class_map`.
        nodata: Class ID of target pixels without a class, as the DataModule
            marks them; the loss and metrics skip it.
        criterion: Loss constructor called with `ignore_index=nodata`.
            Defaults to `torch.nn.CrossEntropyLoss`.
        optimizer: Optimizer class or configured callable, such as
            `partial(torch.optim.AdamW, lr=1e-4)`. Defaults to AdamW
            with a learning rate of 0.001.
        param_groups: Override optimizer options by glob on parameter names.
            The first matching pattern wins. Unmatched parameters use the
            optimizer defaults. For example, `[{"params": "operation.module.encoder.*", "lr": 1e-4}]`
            sets the encoder learning rate. Use `"requires_grad": False`
            to freeze a group.
        lr_scheduler: Scheduler constructor called with the optimizer.
            Omit to keep the learning rate fixed.
        metrics: Names to score during training, validation and testing.
            None or an empty list selects `iou_macro`, `iou_per_class`,
            `accuracy_micro` and `f1_macro`. Other choices are `accuracy_macro`,
            `f1_per_class`, `precision_macro` and `recall_macro`.

    Raises:
        ValueError: The nodata value is a class ID.

    Examples:
        >>> import geosave as gs
        >>> model = gs.create_torch_model("segmentation", num_classes=2, in_channels=4)
        >>> module = SemSegModule(model, num_classes=2, nodata=255)
        >>> trainer.fit(module, datamodule=data)
    """

    def __init__(
        self,
        model: Module,
        num_classes: int,
        *,
        nodata: int,
        criterion: Callable[..., nn.Module] = nn.CrossEntropyLoss,
        optimizer: OptimizerCallable = torch.optim.AdamW,
        param_groups: list[dict[str, Any]] | None = None,
        lr_scheduler: LRSchedulerCallable | None = None,
        metrics: list[SegmentationMetric] | None = None,
    ) -> None:
        super().__init__()

        # Python supplies a live network. LightningCLI supplies a constructor
        # recipe in the checkpoint hyperparameters, which can be saved safely.
        self.save_hyperparameters(ignore="model")
        if "_instantiator" in self.hparams:
            self.save_hyperparameters("model")

        if nodata in range(num_classes):
            raise ValueError(f"nodata {nodata} is a class ID")

        self.model = model
        self.num_classes = num_classes
        self.nodata = nodata
        self.criterion = criterion(ignore_index=nodata)
        self.optimizer = optimizer
        self.param_groups = param_groups
        self.lr_scheduler = lr_scheduler

        task_metrics = SegmentationMetrics(
            num_classes, ignore_index=nodata, metrics=metrics
        )
        self.train_metrics = task_metrics.clone(prefix="train_")
        self.val_metrics = task_metrics.clone(prefix="val_")
        self.test_metrics = task_metrics.clone(prefix="test_")

    def forward(
        self,
        *args: TensorDict | GeoTensor | torch.Tensor,
        **kwargs: GeoTensor | torch.Tensor | None,
    ) -> torch.Tensor | TensorDict:
        """Run the model on a batch of images.

        Args:
            *args: Positional model inputs, including a TensorDict batch.
            **kwargs: Named images with pixels shaped `(B, C, H, W)` or
                `(B, T, C, H, W)` and any optional model inputs.

        Returns:
            Named inputs return logits shaped `(B, classes, H, W)`. A positional
            TensorDict receives the model outputs and is returned in place.
        """
        return self.model(*args, **kwargs)

    def predict_chipped(self, images: TensorDict) -> torch.Tensor:
        """Predict batches of windows and blend logits on one source grid.

        Args:
            images: One complete row with batch size one, keyed by model input name.

        Returns:
            Float32 logits shaped `(1, class, height, width)`.
        """
        data = cast("SemSegDataModule", getattr(self.trainer, "datamodule"))
        (source,) = images.unbind(0)
        chipper = TensorChipper(
            source,
            size=data.chip_size,
            overlap=data.chip_overlap,
            mode=data.chip_padding,
        )
        merger = TensorMerger(chipper, window=data.merge_window)
        for indices in batched(range(len(chipper)), data.batch_size):
            chips = cast(TensorDict, torch.stack([chipper[index] for index in indices]))
            chip_logits = self(**chips)
            for index, logits in zip(indices, chip_logits, strict=True):
                merger.add(index, logits)
        return merger.merge().unsqueeze(0)

    def training_step(self, batch, batch_idx):
        images, target = batch
        logits = self(**images)
        loss = self.criterion(logits, target)

        self.train_metrics.update(logits, target)
        self.log(
            "train_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=target.size(0),
        )

        return loss

    # Per-class metrics compute to a dict, which Lightning logs only as computed values.
    def on_train_epoch_end(self):
        self.log_dict(self.train_metrics.compute())
        self.train_metrics.reset()

    def on_validation_epoch_start(self):
        if self.trainer.world_size > 1:
            raise ValueError("Whole-source validation requires one process.")
        self.val_metrics.reset()

    def validation_step(self, batch, batch_idx):
        images, target = batch
        logits = self.predict_chipped(images)
        self.val_metrics.update(logits, target)

        # Give each labelled source equal weight, regardless of its nodata area.
        if not self.trainer.sanity_checking and (target != self.nodata).any():
            loss = self.criterion(logits, target)
            self.log("val_loss", loss, batch_size=1)

    def on_validation_epoch_end(self):
        if not self.trainer.sanity_checking:
            self.log_dict(self.val_metrics.compute())

    def on_test_epoch_start(self):
        if self.trainer.world_size > 1:
            raise ValueError("Whole-source testing requires one process.")
        self.test_metrics.reset()

    def test_step(self, batch, batch_idx):
        images, target = batch
        logits = self.predict_chipped(images)
        self.test_metrics.update(logits, target)

    def on_test_epoch_end(self):
        self.log_dict(self.test_metrics.compute())

    def configure_optimizers(self) -> OptimizerLRScheduler:
        params = group_parameters(self.model, self.param_groups)
        optimizer = self.optimizer(params)

        if self.lr_scheduler is None:
            return optimizer

        return {"optimizer": optimizer, "lr_scheduler": self.lr_scheduler(optimizer)}
