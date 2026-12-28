"""Learn spatial features by reconstructing hidden pixels."""

from typing import Any

import torch
from lightning import LightningModule
from lightning.pytorch.cli import LRSchedulerCallable, OptimizerCallable
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from torch.nn import functional as F

from geosave.geodata.raster.torch.geotensor import GeoTensor
from geosave.ml.torch.models.module import Module
from geosave.ml.torch.optim.param_groups import group_parameters


class MIMModule(LightningModule):
    """Pretrain a model by minimizing absolute error on hidden pixels.

    The DataModule supplies masked GeoTensors, the original values and
    a boolean mask. Each chip is scored independently with the same mask
    across all bands and dates of the input being reconstructed.

    Args:
        model: Built regression model for band reconstruction.
        variables: Output names in the prepared input's channel order. For a
            series, name every band of the first date, then the second and so on.
        optimizer: Optimizer class and arguments.
        param_groups: Per-parameter optimizer settings selected by glob.
        lr_scheduler: Optional learning rate scheduler class and arguments.
    """

    def __init__(
        self,
        model: Module,
        variables: list[str],
        *,
        optimizer: OptimizerCallable = torch.optim.AdamW,
        param_groups: list[dict[str, Any]] | None = None,
        lr_scheduler: LRSchedulerCallable | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore="model")
        if "_instantiator" in self.hparams:
            self.save_hyperparameters("model")

        self.model = model
        self.variables = variables
        self.optimizer = optimizer
        self.param_groups = param_groups
        self.lr_scheduler = lr_scheduler

    def forward(self, **inputs: torch.Tensor | GeoTensor) -> torch.Tensor:
        """Run the model on a batch of images.

        Args:
            **inputs: Named images with pixels shaped `(B, C, H, W)` or
                `(B, T, C, H, W)` and any optional model inputs.

        Returns:
            Reconstructed pixels shaped `(B, variables, H, W)`.
        """
        estimates = self.model(**inputs)
        if not isinstance(estimates, torch.Tensor) or not estimates.is_floating_point():
            raise TypeError("MIM requires one floating tensor of reconstructed pixels")

        image = inputs[self.model.required_in_keys[0]]
        image_tensor = image.tensor if isinstance(image, GeoTensor) else image
        expected = (
            image_tensor.shape[0],
            len(self.variables),
            *image_tensor.shape[-2:],
        )
        if estimates.shape != expected:
            raise ValueError(
                f"expected reconstruction shaped {expected}, got {tuple(estimates.shape)}"
            )
        return estimates

    def training_step(self, batch, batch_idx):
        images, target, hidden = batch
        estimates = self(**images)
        loss = F.l1_loss(estimates[hidden], target[hidden])
        self.log(
            "train_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=target.size(0),
        )
        return loss

    def validation_step(self, batch, batch_idx):
        images, target, hidden = batch
        estimates = self(**images)
        # Patches cut by the edge of a chip can hide fewer pixels.
        values = target[hidden]
        loss = F.l1_loss(estimates[hidden], values)
        self.log("val_loss", loss, batch_size=values.numel(), prog_bar=True)

    def test_step(self, batch, batch_idx):
        images, target, hidden = batch
        estimates = self(**images)
        values = target[hidden]
        loss = F.l1_loss(estimates[hidden], values)
        self.log("test_loss", loss, batch_size=values.numel())

    def configure_optimizers(self) -> OptimizerLRScheduler:
        params = group_parameters(self.model, self.param_groups)
        optimizer = self.optimizer(params)

        if self.lr_scheduler is None:
            return optimizer

        return {"optimizer": optimizer, "lr_scheduler": self.lr_scheduler(optimizer)}
