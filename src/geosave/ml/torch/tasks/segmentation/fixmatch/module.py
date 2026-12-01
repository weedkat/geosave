"""FixMatch segmentation: confident weak-view classes supervise strong views."""

from typing import Any

import torch
import torch.nn.functional as F
from lightning.pytorch.cli import LRSchedulerCallable, OptimizerCallable
from torch import nn

from geosave.geodata.sampling.layout import ChipMode
from geosave.geodata.sampling.merger import MergeWindow
from geosave.ml.torch.tasks.segmentation.supervised import (
    module as supervised,
)
from .datamodule import TrainingBatch


def pseudo_label_loss(
    logits: torch.Tensor,
    pseudo: torch.Tensor,
    confident: torch.Tensor,
) -> torch.Tensor:
    """Score logits against confident pseudo-labels, averaged over all pixels.

    Unconfident pixels count in the average with zero loss, so the weight of
    the unlabeled term grows as the model grows confident.

    Args:
        logits: ``(B, classes, y, x)`` logits of a strong view.
        pseudo: ``(B, y, x)`` pseudo-labels.
        confident: ``(B, y, x)`` pixels whose pseudo-label is kept.

    Returns:
        Scalar loss.
    """
    loss = F.cross_entropy(logits, pseudo, reduction="none")
    return (loss * confident).mean()


class Module(supervised.Module):
    """Train segmentation with FixMatch: weak views label strong views.

    Confident weak-view classes supervise the strong view. Validation and
    testing are those of supervised training.

    Args:
        model_chain: Ordered stage construction specifications; the last
            stage states `num_classes`.
        ignore_index: Class index excluded from loss and metrics.
        criterion: Labeled loss module. Its `ignore_index` must equal `ignore_index`.
        optimizer: Optimizer class and arguments, built over the parameter groups.
        param_groups: Optimizer options per chain stage, such as an
            encoder's `lr`. None puts every parameter in one group.
        lr_scheduler: Scheduler class and arguments. None keeps the learning
            rate constant.
        lr_scheduler_config: Lightning's scheduler options, such as `interval`.
        metrics: Metric names, such as ``["iou_macro"]``.
        confidence: Weak-view probability a pseudo-label needs to be kept.
        unlabeled_weight: Weight of the unlabeled loss against the labeled one.

    Examples:
        # LightningCLI YAML:
        model:
          class_path: geosave.ml.torch.tasks.segmentation.fixmatch.Module
          init_args:
            confidence: 0.95
            unlabeled_weight: 1.0
            ...  # the supervised Module's arguments
    """

    def __init__(
        self,
        *,
        model_chain: dict[str, dict[str, Any]],
        ignore_index: int,
        criterion: nn.Module,
        optimizer: OptimizerCallable,
        param_groups: dict[str, dict[str, Any]] | None,
        lr_scheduler: LRSchedulerCallable | None,
        lr_scheduler_config: dict[str, Any] | None,
        metrics: list[str],
        chip_size: int,
        overlap: int | float,
        mode: ChipMode,
        window: MergeWindow,
        chip_batch_size: int,
        context: dict[str, str] | None,
        confidence: float,
        unlabeled_weight: float,
    ) -> None:
        super().__init__(
            model_chain=model_chain,
            ignore_index=ignore_index,
            criterion=criterion,
            optimizer=optimizer,
            param_groups=param_groups,
            lr_scheduler=lr_scheduler,
            lr_scheduler_config=lr_scheduler_config,
            metrics=metrics,
            chip_size=chip_size,
            overlap=overlap,
            mode=mode,
            window=window,
            chip_batch_size=chip_batch_size,
            context=context,
        )
        self.confidence = confidence
        self.unlabeled_weight = unlabeled_weight

    # Training reads labeled and unlabeled parts; evaluation keeps the supervised batch.
    def training_step(  # type: ignore[override]
        self, batch: TrainingBatch, batch_idx: int
    ) -> torch.Tensor:
        """Score labeled chips and train strong views on weak-view pseudo-labels.

        Args:
            batch: Labeled and unlabeled parts, as the FixMatch DataModule
                finishes them.
            batch_idx: Lightning batch number.

        Returns:
            Labeled loss plus the weighted unlabeled loss.
        """
        _, target = batch["labeled"]
        weak = batch["unlabeled"]["weak"]
        strong = batch["unlabeled"]["strong"]

        # Labeled loss.
        labeled_loss = self.labeled_loss(batch["labeled"])

        # Confident weak-view classes become the strong view's labels.
        with torch.no_grad():
            confidence, pseudo = self(**weak).softmax(dim=1).max(dim=1)
        confident = confidence >= self.confidence
        unlabeled_loss = pseudo_label_loss(self(**strong), pseudo, confident)

        loss = labeled_loss + self.unlabeled_weight * unlabeled_loss

        batch_size = target.shape[0]
        self.log(
            "train_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )
        self.log(
            "train_unlabeled_loss",
            unlabeled_loss,
            on_step=True,
            on_epoch=True,
            batch_size=batch_size,
        )
        self.log(
            "train_confident",
            confident.float().mean(),
            on_step=True,
            on_epoch=True,
            batch_size=batch_size,
        )
        self.log_dict(self.train_metrics, on_epoch=True, batch_size=batch_size)
        return loss
