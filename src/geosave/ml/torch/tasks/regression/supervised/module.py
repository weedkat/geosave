"""Supervised regression on finite measurements, evaluated on the original grid."""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import torch
from lightning import LightningModule
from lightning.pytorch.cli import LRSchedulerCallable, OptimizerCallable
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from torch import nn

from geosave.geodata.raster.sampling.merger import RasterMerger
from geosave.ml.torch.metrics.base import has_updates
from geosave.ml.torch.metrics.regression import RegressionMetrics
from geosave.ml.torch.models.composition.model import Model
from geosave.ml.torch.optim.param_groups import group_parameters

if TYPE_CHECKING:
    from .datamodule import RegressionDataModule


class RegressionModule(LightningModule):
    """Train on continuous target values and evaluate merged source estimates.

    The model returns a floating tensor shaped `(batch, variable, y, x)`.
    The loss and metrics pool all finite target entries. A pixel may have a
    measurement for one variable and a missing value for another.

    Args:
        model: Built regression model.
        variables: Target names in model output order, matching the DataModule.
        criterion: Loss class applied to the finite measurements and their estimates.
        optimizer: Optimizer class and arguments.
        param_groups: Per-parameter optimizer settings selected by glob.
        lr_scheduler: Optional learning rate scheduler class and arguments.
        metrics: Names among `mae`, `rmse` and `r2`. None selects all three.

    Examples:
        >>> import geosave as gs
        >>> model = gs.create_torch_model("regression", in_channels=4, input_size=32, out_channels=1)
        >>> module = RegressionModule(model, variables=["height"])
        >>> trainer.fit(module, datamodule=data)
    """

    def __init__(
        self,
        model: Model,
        variables: list[str],
        *,
        criterion: Callable[..., nn.Module] = nn.MSELoss,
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
        self.variables = variables
        self.criterion = criterion()
        self.optimizer = optimizer
        self.param_groups = param_groups
        self.lr_scheduler = lr_scheduler

        task_metrics = RegressionMetrics(metrics)
        self.train_metrics = task_metrics.clone(prefix="train_")
        self.val_metrics = task_metrics.clone(prefix="val_")
        self.test_metrics = task_metrics.clone(prefix="test_")

    def forward(self, **inputs: torch.Tensor) -> torch.Tensor:
        """Return one estimate per variable and pixel on the input chip grid."""
        estimates = self.model(**inputs)
        if not isinstance(estimates, torch.Tensor) or not estimates.is_floating_point():
            raise TypeError("regression requires one floating tensor of estimates")

        context = self.model.context
        pixels = next(tensor for key, tensor in inputs.items() if key not in context)
        expected = (pixels.shape[0], len(self.variables), *pixels.shape[-2:])
        if estimates.shape != expected:
            raise ValueError(
                f"expected estimates shaped {expected}, got {tuple(estimates.shape)}"
            )
        return estimates

    def training_step(self, batch, batch_idx):
        pixels, context, target = batch

        estimates = self(**pixels, **context)
        known = target.isfinite()
        paired_estimates = estimates[known]
        measurements = target[known]
        loss = self.criterion(paired_estimates, measurements)

        self.train_metrics.update(paired_estimates, measurements)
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

    def on_validation_epoch_start(self):
        if self.trainer.world_size > 1:
            raise ValueError("Whole-source validation requires one process.")

        self.val_metrics.reset()
        data = cast("RegressionDataModule", getattr(self.trainer, "datamodule"))
        self.val_dataset = data.val_dataset
        self.val_merger = RasterMerger(
            self.val_dataset.chipper, window=data.merge_window, store=None
        )

    def validation_step(self, batch, batch_idx):
        pixels, context, indices = batch
        batch_estimates = self(**pixels, **context).float().cpu().numpy()

        for index, chip_estimates in zip(
            indices.tolist(), batch_estimates, strict=True
        ):
            source_index = self.val_merger.add(index, chip_estimates)
            if source_index is None:
                continue

            source_estimates = torch.from_numpy(self.val_merger.merge(source_index))
            target = self.val_dataset.targets[source_index].gs.to_tensor()
            known = target.isfinite()
            if not known.any():
                continue

            estimates = source_estimates[known].to(self.device)
            measurements = target[known].to(self.device)
            self.val_metrics.update(estimates, measurements)

            if not self.trainer.sanity_checking:
                loss = self.criterion(estimates, measurements)
                self.log("val_loss", loss, batch_size=1)

    def on_validation_epoch_end(self):
        if not self.trainer.sanity_checking:
            self.val_merger.check_complete()
            if not has_updates(self.val_metrics):
                raise ValueError("validation has no finite target values")
            self.log_dict(self.val_metrics.compute())

        del self.val_merger, self.val_dataset

    def on_test_epoch_start(self):
        if self.trainer.world_size > 1:
            raise ValueError("Whole-source testing requires one process.")

        self.test_metrics.reset()
        data = cast("RegressionDataModule", getattr(self.trainer, "datamodule"))
        self.test_dataset = data.test_dataset
        self.test_merger = RasterMerger(
            self.test_dataset.chipper, window=data.merge_window, store=None
        )

    def test_step(self, batch, batch_idx):
        pixels, context, indices = batch
        batch_estimates = self(**pixels, **context).float().cpu().numpy()

        for index, chip_estimates in zip(
            indices.tolist(), batch_estimates, strict=True
        ):
            source_index = self.test_merger.add(index, chip_estimates)
            if source_index is None:
                continue

            source_estimates = torch.from_numpy(self.test_merger.merge(source_index))
            target = self.test_dataset.targets[source_index].gs.to_tensor()
            known = target.isfinite()
            if not known.any():
                continue

            estimates = source_estimates[known].to(self.device)
            measurements = target[known].to(self.device)
            self.test_metrics.update(estimates, measurements)

    def on_test_epoch_end(self):
        self.test_merger.check_complete()
        if not has_updates(self.test_metrics):
            raise ValueError("test split has no finite target values")

        self.log_dict(self.test_metrics.compute())
        del self.test_merger, self.test_dataset

    def configure_optimizers(self) -> OptimizerLRScheduler:
        params = group_parameters(self.model, self.param_groups)
        optimizer = self.optimizer(params)

        if self.lr_scheduler is None:
            return optimizer

        return {"optimizer": optimizer, "lr_scheduler": self.lr_scheduler(optimizer)}
