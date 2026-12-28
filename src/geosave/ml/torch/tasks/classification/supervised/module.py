"""Supervised classification of whole spatial samples."""

from collections.abc import Callable
from typing import Any

import torch
from lightning import LightningModule
from lightning.pytorch.cli import LRSchedulerCallable, OptimizerCallable
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from torch import nn

from geosave.geodata.raster.torch.geotensor import GeoTensor
from geosave.ml.torch.metrics.classification import ClassificationMetrics
from geosave.ml.torch.models.module import Module
from geosave.ml.torch.optim.param_groups import group_parameters


class ClassificationModule(LightningModule):
    """Train and score one prediction for each labelled sample.

    The model returns logits shaped `(batch, class)`. The target is an
    int64 tensor shaped `(batch,)` with one class ID per sample.

    Args:
        model: Built classification model.
        num_classes: Number of classes in the DataModule's class map.
        criterion: Loss class applied to the logits and class IDs.
        optimizer: Optimizer class and arguments.
        param_groups: Per-parameter optimizer settings selected by glob.
        lr_scheduler: Optional learning rate scheduler class and arguments.
        metrics: Names supported by ClassificationMetrics. Defaults to micro
            and macro accuracy, macro F1 and Cohen's kappa.

    Examples:
        >>> import geosave as gs
        >>> model = gs.create_torch_model("classification", in_channels=4, input_size=64)
        >>> module = ClassificationModule(model, num_classes=2)
        >>> trainer.fit(module, datamodule=data)
    """

    def __init__(
        self,
        model: Module,
        num_classes: int,
        *,
        criterion: Callable[..., nn.Module] = nn.CrossEntropyLoss,
        optimizer: OptimizerCallable = torch.optim.AdamW,
        param_groups: list[dict[str, Any]] | None = None,
        lr_scheduler: LRSchedulerCallable | None = None,
        metrics: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore="model")
        if "_instantiator" in self.hparams:
            self.save_hyperparameters("model")

        self.model = model
        self.num_classes = num_classes
        self.criterion = criterion()
        self.optimizer = optimizer
        self.param_groups = param_groups
        self.lr_scheduler = lr_scheduler

        task_metrics = ClassificationMetrics(num_classes, metrics=metrics)
        self.train_metrics = task_metrics.clone(prefix="train_")
        self.val_metrics = task_metrics.clone(prefix="val_")
        self.test_metrics = task_metrics.clone(prefix="test_")

    def forward(self, **inputs: torch.Tensor | GeoTensor) -> torch.Tensor:
        """Run the model on a batch of images.

        Args:
            **inputs: Named images with pixels shaped `(B, C, H, W)` or
                `(B, T, C, H, W)` and any optional model inputs.

        Returns:
            Class logits shaped `(B, classes)`.
        """
        logits = self.model(**inputs)
        if not isinstance(logits, torch.Tensor) or not logits.is_floating_point():
            raise TypeError("classification requires one floating tensor of logits")

        image = inputs[self.model.required_in_keys[0]]
        batch_size = image.shape[0]
        expected = (batch_size, self.num_classes)
        if logits.shape != expected:
            raise ValueError(
                f"expected logits shaped {expected}, got {tuple(logits.shape)}"
            )
        return logits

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

    def on_train_epoch_end(self):
        self.log_dict(self.train_metrics.compute())
        self.train_metrics.reset()

    def validation_step(self, batch, batch_idx):
        images, target = batch

        logits = self(**images)
        loss = self.criterion(logits, target)

        self.val_metrics.update(logits, target)
        self.log("val_loss", loss)

    def on_validation_epoch_end(self):
        self.log_dict(self.val_metrics.compute())
        self.val_metrics.reset()

    def test_step(self, batch, batch_idx):
        images, target = batch
        logits = self(**images)
        self.test_metrics.update(logits, target)

    def on_test_epoch_end(self):
        self.log_dict(self.test_metrics.compute())
        self.test_metrics.reset()

    def configure_optimizers(self) -> OptimizerLRScheduler:
        params = group_parameters(self.model, self.param_groups)
        optimizer = self.optimizer(params)

        if self.lr_scheduler is None:
            return optimizer

        return {"optimizer": optimizer, "lr_scheduler": self.lr_scheduler(optimizer)}
