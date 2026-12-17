"""FixMatch segmentation with pixelwise pseudo-labels."""

from collections.abc import Callable
from typing import Any

import torch
from lightning.pytorch.cli import LRSchedulerCallable, OptimizerCallable
from torch import nn
from torch.nn import functional as F

from geosave.ml.torch.metrics.segmentation import SegmentationMetric
from geosave.ml.torch.models.composition.model import Model
from geosave.ml.torch.tasks.segmentation.supervised.module import (
    SemSegModule as SupervisedSemSegModule,
)


class SemSegModule(SupervisedSemSegModule):
    """Train on labelled chips and confident predictions from unlabelled chips.

    The weak view supplies a class and confidence for each pixel. The strong
    view learns from those classes on the same grid. Only labelled chips
    contribute to training metrics. Validation, testing and release follow
    supervised segmentation.

    Args:
        model: Built segmentation model, as for supervised training.
        num_classes: Number of output classes.
        nodata: Labelled targets with this class ID are ignored.
        confidence: Minimum weak-view probability for a pseudo-label.
        unlabeled_weight: Multiplier for the unlabelled loss.
        criterion: Labelled loss class, called with `ignore_index=nodata`.
        optimizer: Optimizer class and arguments.
        param_groups: Per-parameter optimizer settings selected by glob.
        lr_scheduler: Scheduler class and arguments.
        metrics: Training and evaluation metric names.
    """

    def __init__(
        self,
        model: Model,
        num_classes: int,
        *,
        nodata: int,
        confidence: float = 0.95,
        unlabeled_weight: float = 1.0,
        criterion: Callable[..., nn.Module] = nn.CrossEntropyLoss,
        optimizer: OptimizerCallable = torch.optim.AdamW,
        param_groups: list[dict[str, Any]] | None = None,
        lr_scheduler: LRSchedulerCallable | None = None,
        metrics: list[SegmentationMetric] | None = None,
    ) -> None:
        super().__init__(
            model,
            num_classes,
            nodata=nodata,
            criterion=criterion,
            optimizer=optimizer,
            param_groups=param_groups,
            lr_scheduler=lr_scheduler,
            metrics=metrics,
        )
        if not 0 <= confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        if unlabeled_weight < 0:
            raise ValueError("unlabeled_weight must be non-negative")

        self.confidence = confidence
        self.unlabeled_weight = unlabeled_weight

    def training_step(self, batch, batch_idx):
        pixels, context, target = batch["labeled"]
        weak = batch["unlabeled"]["weak"]
        strong = batch["unlabeled"]["strong"]

        logits = self(**pixels, **context)
        labeled_loss = self.criterion(logits, target)

        with torch.no_grad():
            weak_logits = self(**weak)
            confidence, pseudo_labels = weak_logits.softmax(dim=1).max(dim=1)
            confident = confidence >= self.confidence

        strong_logits = self(**strong)
        pixel_loss = F.cross_entropy(strong_logits, pseudo_labels, reduction="none")
        # Average over the entire grid so low coverage reduces the unlabelled term.
        unlabeled_loss = (pixel_loss * confident).mean()
        loss = labeled_loss + self.unlabeled_weight * unlabeled_loss

        self.train_metrics.update(logits, target)
        self.log(
            "train_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=target.size(0),
        )
        self.log("train_labeled_loss", labeled_loss, batch_size=target.size(0))
        self.log(
            "train_unlabeled_loss", unlabeled_loss, batch_size=strong_logits.size(0)
        )
        self.log(
            "train_confident",
            confident.float().mean(),
            batch_size=strong_logits.size(0),
        )

        return loss
