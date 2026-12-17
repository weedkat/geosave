"""Supervised segmentation: per-pixel class logits trained on chips and their targets."""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import torch
from lightning import LightningModule
from lightning.pytorch.cli import LRSchedulerCallable, OptimizerCallable
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from torch import nn

from geosave.geodata.raster.sampling.merger import RasterMerger
from geosave.ml.torch.metrics.base import has_updates
from geosave.ml.torch.metrics.segmentation import (
    SegmentationMetric,
    SegmentationMetrics,
)
from geosave.ml.torch.models.composition.model import Model
from geosave.ml.torch.optim.param_groups import group_parameters

if TYPE_CHECKING:
    from .datamodule import SemSegDataModule


class SemSegModule(LightningModule):
    """Train a segmentation model on chips of class IDs: tensors in, logits, loss and metrics out.

    ```text
    training_step     in   (pixels, context, target): {input: (batch, band, y, x)}, {name: tensor}, (batch, y, x) class IDs
                      out  loss = criterion(model(...), target)
    validation_step   in   (pixels, context, chip_indexes) in spatial order
                      out  merge chip logits on the source grid and score the whole
                           group when its last chip arrives (val_loss and metrics)
    test              alike, on the test tiles
    ```

    Each training batch must contain at least one labelled pixel.
    Each evaluation epoch uses a separate merger for chip logits.
    The Dataset supplies the full target when a source is complete.
    Evaluation and prediction use the same merged logits.

    Args:
        model: A `Model` consuming named rasters and derived context.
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
            optimizer defaults. For example, `[{"params": "module.encoder.*", "lr": 1e-4}]`
            sets the encoder learning rate. Use `"requires_grad": False`
            to freeze a group.
        lr_scheduler: Scheduler constructor called with the optimizer.
            Omit to keep the learning rate fixed.
        metrics: Names to score during training, validation and testing.
            None or an empty list selects `iou_macro`, `iou_per_class`,
            `accuracy_micro` and `f1_macro`. Other choices are `accuracy_macro`,
            `f1_per_class`, `precision_macro` and `recall_macro`.

    Raises:
        TypeError: The supplied network is missing the GeoSave `Model` interface.
        ValueError: The nodata value is a class ID.

    Examples:
        >>> import geosave as gs
        >>> model = gs.create_torch_model("segmentation", num_classes=2, in_channels=4)
        >>> module = SemSegModule(model, num_classes=2, nodata=255)
        >>> trainer.fit(module, datamodule=data)
    """

    def __init__(
        self,
        model: Model,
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
        if not isinstance(model, Model):
            raise TypeError(
                "Expected a geosave.ml.torch.Model. Use Module.wrap for a PyTorch network."
            )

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

    def forward(self, **inputs: torch.Tensor) -> torch.Tensor:
        context = self.model.context
        pixels = next(tensor for key, tensor in inputs.items() if key not in context)
        logits = self.model(**inputs)
        if not isinstance(logits, torch.Tensor) or not logits.is_floating_point():
            raise TypeError("segmentation requires one floating tensor of logits")

        expected = (pixels.shape[0], self.num_classes, *pixels.shape[-2:])
        if logits.shape != expected:
            raise ValueError(
                f"expected logits shaped {expected}, got {tuple(logits.shape)}"
            )
        return logits

    def training_step(self, batch, batch_idx):
        pixels, context, target = batch

        logits = self(**pixels, **context)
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
        data = cast("SemSegDataModule", getattr(self.trainer, "datamodule"))
        self.val_dataset = data.val_dataset
        self.val_merger = RasterMerger(
            self.val_dataset.chipper, window=data.merge_window, store=None
        )

    def validation_step(self, batch, batch_idx):
        pixels, context, chip_indexes = batch
        batch_logits = self(**pixels, **context).float().cpu().numpy()

        for chip_index, chip_logits in zip(
            chip_indexes.tolist(), batch_logits, strict=True
        ):
            source_index = self.val_merger.add(chip_index, chip_logits)
            if source_index is None:
                continue

            source_logits = torch.from_numpy(self.val_merger.merge(source_index))
            target = self.val_dataset.targets[source_index].gs.to_tensor()
            if (target == self.nodata).all():
                continue

            source_logits = source_logits.unsqueeze(0).to(self.device)
            target = target.unsqueeze(0).to(self.device)
            self.val_metrics.update(source_logits, target)

            if not self.trainer.sanity_checking:
                # Each labelled source contributes once to the epoch mean.
                loss = self.criterion(source_logits, target)
                self.log("val_loss", loss, batch_size=1)

    def on_validation_epoch_end(self):
        # Lightning's sanity check can stop partway through a source.
        if not self.trainer.sanity_checking:
            self.val_merger.check_complete()
            if not has_updates(self.val_metrics):
                raise ValueError("validation has no labelled target pixels")
            self.log_dict(self.val_metrics.compute())

        del self.val_merger, self.val_dataset

    def on_test_epoch_start(self):
        if self.trainer.world_size > 1:
            raise ValueError("Whole-source testing requires one process.")

        self.test_metrics.reset()
        data = cast("SemSegDataModule", getattr(self.trainer, "datamodule"))
        self.test_dataset = data.test_dataset
        self.test_merger = RasterMerger(
            self.test_dataset.chipper, window=data.merge_window, store=None
        )

    def test_step(self, batch, batch_idx):
        pixels, context, chip_indexes = batch
        batch_logits = self(**pixels, **context).float().cpu().numpy()

        for chip_index, chip_logits in zip(
            chip_indexes.tolist(), batch_logits, strict=True
        ):
            source_index = self.test_merger.add(chip_index, chip_logits)
            if source_index is None:
                continue

            source_logits = torch.from_numpy(self.test_merger.merge(source_index))
            target = self.test_dataset.targets[source_index].gs.to_tensor()
            if (target == self.nodata).all():
                continue

            source_logits = source_logits.unsqueeze(0).to(self.device)
            target = target.unsqueeze(0).to(self.device)
            self.test_metrics.update(source_logits, target)

    def on_test_epoch_end(self):
        self.test_merger.check_complete()
        if not has_updates(self.test_metrics):
            raise ValueError("test split has no labelled target pixels")

        self.log_dict(self.test_metrics.compute())
        del self.test_merger, self.test_dataset

    def configure_optimizers(self) -> OptimizerLRScheduler:
        params = group_parameters(self.model, self.param_groups)
        optimizer = self.optimizer(params)

        if self.lr_scheduler is None:
            return optimizer

        return {"optimizer": optimizer, "lr_scheduler": self.lr_scheduler(optimizer)}
