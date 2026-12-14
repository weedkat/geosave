"""Supervised classification of whole spatial samples."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
from lightning import LightningModule
from lightning.pytorch.cli import LRSchedulerCallable, OptimizerCallable
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from torch import nn

from geosave.ml.torch.metrics.classification import ClassificationMetrics
from geosave.ml.torch.model.chain.chain import ModelChain
from geosave.ml.torch.optim.param_groups import group_parameters


@dataclass
class EncoderConfig:
    """Build a classifier from an encoder and the pooled classification head.

    Args:
        encoder: Registered encoder name.
        pretrained: Load the encoder's upstream weights.
        in_channels: Number of image input bands.
        input_size: Image side in pixels for encoders that require it.
        encoder_weights: Encoder weight identifier.
        encoder_args: Additional encoder arguments.
        dropout: Dropout probability before the head's linear projection.
    """

    encoder: str
    pretrained: bool = False
    in_channels: int | None = None
    input_size: int | None = None
    encoder_weights: str | None = None
    encoder_args: dict[str, Any] = field(default_factory=dict)
    dropout: float = 0.0

    def build(self, num_classes: int) -> ModelChain:
        """Return a chain with one logit per class for each image."""
        encoder_args = dict(self.encoder_args)
        if self.encoder_weights is not None:
            encoder_args["weights"] = self.encoder_weights
        if self.pretrained:
            encoder_args["pretrained"] = True
        if self.in_channels is not None:
            encoder_args["in_channels"] = self.in_channels

        config = {
            "encoder": {"name": self.encoder, "init_args": encoder_args},
            "head": {"name": "classification", "init_args": {"dropout": self.dropout}},
        }
        return ModelChain.from_config(
            config, num_classes=num_classes, input_size=self.input_size
        )


class ClassificationModule(LightningModule):
    """Train and score one prediction for each labelled sample.

    The model returns logits shaped `(batch, class)`. The target is an
    int64 tensor shaped `(batch,)` with one class ID per sample.

    Args:
        model: Encoder settings or a model chain built in Python.
        num_classes: Number of classes in the DataModule's class map.
        criterion: Loss class applied to the logits and class IDs.
        optimizer: Optimizer class and arguments.
        param_groups: Per-parameter optimizer settings selected by glob.
        lr_scheduler: Optional learning rate scheduler class and arguments.
        metrics: Names supported by ClassificationMetrics. Defaults to micro
            and macro accuracy, macro F1 and Cohen's kappa.

    Examples:
        >>> config = EncoderConfig("small_cnn", in_channels=4, input_size=64)
        >>> module = ClassificationModule(config, num_classes=2)
        >>> trainer.fit(module, datamodule=data)
    """

    def __init__(
        self,
        model: EncoderConfig | ModelChain,
        num_classes: int,
        *,
        criterion: Callable[..., nn.Module] = nn.CrossEntropyLoss,
        optimizer: OptimizerCallable = torch.optim.AdamW,
        param_groups: list[dict[str, Any]] | None = None,
        lr_scheduler: LRSchedulerCallable | None = None,
        metrics: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        if isinstance(model, EncoderConfig):
            model = model.build(num_classes)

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

    def forward(self, **inputs: torch.Tensor) -> torch.Tensor:
        """Return one vector of class logits for each sample in the batch."""
        logits = self.model(**inputs)
        if not isinstance(logits, torch.Tensor) or not logits.is_floating_point():
            raise TypeError("classification requires one floating tensor of logits")

        pixels = inputs[self.model.pixel_inputs[0]]
        expected = (pixels.shape[0], self.num_classes)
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
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def on_train_epoch_end(self):
        self.log_dict(self.train_metrics.compute())
        self.train_metrics.reset()

    def validation_step(self, batch, batch_idx):
        pixels, context, target = batch

        logits = self(**pixels, **context)
        loss = self.criterion(logits, target)

        self.val_metrics.update(logits, target)
        self.log("val_loss", loss)

    def on_validation_epoch_end(self):
        self.log_dict(self.val_metrics.compute())
        self.val_metrics.reset()

    def test_step(self, batch, batch_idx):
        pixels, context, target = batch
        logits = self(**pixels, **context)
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
