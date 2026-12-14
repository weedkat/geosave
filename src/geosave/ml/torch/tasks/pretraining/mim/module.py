"""Learn spatial features by reconstructing hidden pixels."""

from typing import Any

import torch
from lightning import LightningModule
from lightning.pytorch.cli import LRSchedulerCallable, OptimizerCallable
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from torch.nn import functional as F

from geosave.ml.torch.model.chain.chain import ModelChain
from geosave.ml.torch.optim.param_groups import group_parameters
from geosave.ml.torch.tasks.regression.supervised.module import EncoderDecoderConfig


class MIMModule(LightningModule):
    """Pretrain a model chain by minimizing absolute error on hidden pixels.

    The DataModule supplies masked inputs, context, the original values and
    a boolean mask. Each chip is scored independently with the same mask
    across all bands and dates of the input being reconstructed.

    Args:
        model: Encoder and decoder settings for a regression head, or a built chain.
        variables: Output names in the prepared input's channel order. For a
            series, name every band of the first date, then the second and so on.
        optimizer: Optimizer class and arguments.
        param_groups: Per-parameter optimizer settings selected by glob.
        lr_scheduler: Optional learning rate scheduler class and arguments.
    """

    def __init__(
        self,
        model: EncoderDecoderConfig | ModelChain,
        variables: list[str],
        *,
        optimizer: OptimizerCallable = torch.optim.AdamW,
        param_groups: list[dict[str, Any]] | None = None,
        lr_scheduler: LRSchedulerCallable | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        if isinstance(model, EncoderDecoderConfig):
            model = model.build(variables)

        self.model = model
        self.variables = variables
        self.optimizer = optimizer
        self.param_groups = param_groups
        self.lr_scheduler = lr_scheduler

    def forward(self, **inputs: torch.Tensor) -> torch.Tensor:
        """Reconstruct every output channel on the input chip grid."""
        estimates = self.model(**inputs)
        if not isinstance(estimates, torch.Tensor) or not estimates.is_floating_point():
            raise TypeError("MIM requires one floating tensor of reconstructed pixels")

        image = inputs[self.model.pixel_inputs[0]]
        expected = (image.shape[0], len(self.variables), *image.shape[-2:])
        if estimates.shape != expected:
            raise ValueError(
                f"expected reconstruction shaped {expected}, got {tuple(estimates.shape)}"
            )
        return estimates

    def training_step(self, batch, batch_idx):
        pixels, context, target, hidden = batch
        estimates = self(**pixels, **context)
        loss = F.l1_loss(estimates[hidden], target[hidden])
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        pixels, context, target, hidden = batch
        estimates = self(**pixels, **context)
        # Patches cut by the edge of a chip can hide fewer pixels.
        values = target[hidden]
        loss = F.l1_loss(estimates[hidden], values)
        self.log("val_loss", loss, batch_size=values.numel(), prog_bar=True)

    def test_step(self, batch, batch_idx):
        pixels, context, target, hidden = batch
        estimates = self(**pixels, **context)
        values = target[hidden]
        loss = F.l1_loss(estimates[hidden], values)
        self.log("test_loss", loss, batch_size=values.numel())

    def configure_optimizers(self) -> OptimizerLRScheduler:
        params = group_parameters(self.model, self.param_groups)
        optimizer = self.optimizer(params)

        if self.lr_scheduler is None:
            return optimizer

        return {"optimizer": optimizer, "lr_scheduler": self.lr_scheduler(optimizer)}
