"""Supervised segmentation: train on labelled chips, evaluate on merged tiles."""

from typing import Any, cast

import torch
import xarray as xr
from lightning import LightningModule
from lightning.pytorch.cli import LRSchedulerCallable, OptimizerCallable
from torch import nn
from torchmetrics import MetricCollection

import geosave as gs
from geosave.geodata.sampling.layout import ChipMode
from geosave.geodata.sampling.merger import MergeWindow
from geosave.ml.torch import ModelChain
from geosave.ml.torch.metrics.segmentation import SegmentationMetrics
from geosave.ml.torch.optim.configure import configure_optimizers

from .dataset import InputSample, Sample

EvaluationBatch = tuple[list[xr.DataTree], list[xr.DataArray]]


class Module(LightningModule):
    """Train on prepared segmentation chips; evaluate whole tiles as the pipeline predicts them.

    ```text
    training        (inputs, target) -> model(**inputs) -> logits (batch, class, y, x) vs target
    evaluation      (tiles, labels), per tile:
      chips         RasterChipper(tile, size=chip_size, ...) -> batches of chip_batch_size
      logits        model(**pixels, **context) per batch, merged by RasterMerger(window)
      merged        (1, class, y, x) on the tile's grid vs labels (1, y, x)
    ```

    Args:
        model_chain: Ordered stage specifications. Each selects a registered
            name or class_path with init_args. The last stage states the class
            count as `num_classes`.
        ignore_index: Class index excluded from loss and metrics.
        criterion: Loss module. Its `ignore_index` must equal `ignore_index`.
        optimizer: Optimizer class and arguments, built over the parameter groups.
        param_groups: Optimizer options per chain stage, such as an encoder's
            `lr`. None puts every parameter in one group.
        lr_scheduler: Scheduler class and arguments. None keeps the learning
            rate constant.
        lr_scheduler_config: Lightning's scheduler options, such as `interval`.
        metrics: Metric names, such as `iou_macro`.
        chip_size: Height and width of the chips a tile is cut into for evaluation.
        overlap: Pixels neighbouring chips share, or a fraction of `chip_size` in [0, 1).
        mode: Edge policy of the chipper, such as "reflect" or "shift".
        window: Taper weighting overlapping logits, such as "boxcar" or "hann".
        chip_batch_size: Chips per model call during evaluation.
        context: Model input names mapped to the context readers of each chip,
            names in `CONTEXT_READERS` such as `{"centroid": "centroid"}`;
            None reads no context.

    Raises:
        ValueError: The criterion ignores another index than `ignore_index`.

    Examples:
        # LightningCLI YAML:
        model:
          class_path: geosave.ml.torch.tasks.segmentation.supervised.Module
          init_args:
            model_chain:
              encoder: {name: dinov3, init_args: {in_channels: 4}}
              decoder: {name: dpt}
              head: {name: segmentation, init_args: {num_classes: 2}}
            ignore_index: 255
            criterion: {class_path: torch.nn.CrossEntropyLoss, init_args: {ignore_index: 255}}
            optimizer: {class_path: torch.optim.AdamW, init_args: {lr: 0.001}}
            param_groups: null
            lr_scheduler: null
            lr_scheduler_config: null
            metrics: [iou_macro, f1_macro]
            chip_size: 224
            overlap: 0.25
            mode: reflect
            window: hann
            chip_batch_size: 8
            context: null
    """

    model: ModelChain
    num_classes: int
    train_metrics: MetricCollection
    val_metrics: MetricCollection
    test_metrics: MetricCollection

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
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        if getattr(criterion, "ignore_index", None) != ignore_index:
            raise ValueError("criterion.ignore_index must equal ignore_index")

        self.model_chain = model_chain
        self.ignore_index = ignore_index
        self.criterion = criterion
        self.optimizer = optimizer
        self.param_groups = param_groups
        self.lr_scheduler = lr_scheduler
        self.lr_scheduler_config = lr_scheduler_config
        self.metric_names = metrics
        self.chip_size = chip_size
        self.overlap = overlap
        self.mode: ChipMode = mode
        self.window: MergeWindow = window
        self.chip_batch_size = chip_batch_size
        self.context = {} if context is None else context

    def configure_model(self) -> None:
        """Build the chain, then the metrics its head's `num_classes` sizes."""
        if hasattr(self, "model"):
            return

        self.model = ModelChain.from_config(self.model_chain)

        last = list(self.model_chain)[-1]
        # The head states it; nn.Module types its attributes as Tensor | Module.
        self.num_classes = cast(int, self.model.get_submodule(last).num_classes)

        # Lightning runs setup before configure_model, so metrics are built here.
        metrics = SegmentationMetrics(
            num_classes=self.num_classes,
            ignore_index=self.ignore_index,
            metrics=self.metric_names,
        )
        self.train_metrics = metrics.clone(prefix="train_")
        self.val_metrics = metrics.clone(prefix="val_")
        self.test_metrics = metrics.clone(prefix="test_")

    def configure_optimizers(self) -> Any:
        """Return the optimizer, with its scheduler when one is configured."""
        return configure_optimizers(
            self.model,
            self.optimizer,
            self.param_groups,
            self.lr_scheduler,
            self.lr_scheduler_config,
        )

    def forward(self, **inputs: torch.Tensor) -> torch.Tensor:
        """Return raw per-pixel logits shaped `(batch, class, y, x)`.

        Args:
            **inputs: Named tensors prepared for the chain, such as `image`
                and, for a model that uses them, `centroid`, `year` and
                `day_of_year`.
        """
        return self.model(**inputs)

    def labeled_loss(self, batch: Sample) -> torch.Tensor:
        """Score known labels and update their metrics, including all-ignored batches."""
        inputs, target = batch
        logits = self(**inputs)
        if target.ne(self.ignore_index).any():
            self.train_metrics.update(logits, target)
            return self.criterion(logits, target)
        return logits.sum() * 0

    def training_step(self, batch: Sample, batch_idx: int) -> torch.Tensor:
        """Return the chip loss and log it with the class metrics."""
        loss = self.labeled_loss(batch)
        batch_size = len(batch[1])
        self.log(
            "train_loss", loss, on_epoch=True, prog_bar=True, batch_size=batch_size
        )
        self.log_dict(self.train_metrics, on_epoch=True, batch_size=batch_size)

        return loss

    def validation_step(
        self, batch: EvaluationBatch, batch_idx: int
    ) -> dict[str, torch.Tensor]:
        """Log the loss and metrics of each tile's merged logits.

        Args:
            batch: Prepared tiles and their class IDs, as lists.
            batch_idx: Lightning's batch position; unused by this task.

        Returns:
            The first tile's merged `logits` and `label`, for callbacks such
            as `DensePredictionLogger`.
        """
        tiles, labels = batch

        outputs = []
        for tile, label in zip(tiles, labels, strict=True):
            logits, target = self.merge_tile_logits(tile, label)

            loss = self.criterion(logits, target)
            self.log("val_loss", loss, on_epoch=True, prog_bar=True, batch_size=1)
            self.val_metrics.update(logits, target)
            outputs.append({"logits": logits, "label": target})

        self.log_dict(self.val_metrics, on_epoch=True, batch_size=len(tiles))

        return outputs[0]

    def test_step(
        self, batch: EvaluationBatch, batch_idx: int
    ) -> dict[str, torch.Tensor]:
        """Log the metrics of each tile's merged logits.

        Args:
            batch: Prepared tiles and their class IDs, as lists.
            batch_idx: Lightning's batch position; unused by this task.

        Returns:
            The first tile's merged `logits` and `label`, for callbacks.
        """
        tiles, labels = batch

        outputs = []
        for tile, label in zip(tiles, labels, strict=True):
            logits, target = self.merge_tile_logits(tile, label)
            self.test_metrics.update(logits, target)
            outputs.append({"logits": logits, "label": target})

        self.log_dict(self.test_metrics, on_epoch=True, batch_size=len(tiles))

        return outputs[0]

    def merge_tile_logits(
        self, tile: xr.DataTree, label: xr.DataArray
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a tile's logits merged from its chips, and its class IDs, as tensors.

        Returns:
            Logits `(1, class, y, x)` and int64 class IDs `(1, y, x)` on the
            tile's grid; a pixel no chip reached is `ignore_index`.
        """
        chipper = gs.RasterChipper(
            tile, size=self.chip_size, overlap=self.overlap, mode=self.mode
        )
        merger = gs.RasterMerger(chipper, window=self.window)

        for batch in chipper.iter_batches(self.chip_batch_size):
            pixels, context_tensors = batch.to_tensor(context=self.context)

            inputs = {}
            for name, tensor in pixels.items():
                inputs[name] = tensor.to(self.device, torch.float32)
            for name, tensor in context_tensors.items():
                inputs[name] = tensor.to(self.device)

            logits = self(**inputs).detach().float().cpu().numpy()

            for location, chip_logits in zip(batch.locations, logits, strict=True):
                merger.add(location, chip_logits)

        (merged,) = merger.merge()
        logits = torch.from_numpy(merged.to_numpy()).unsqueeze(0).to(self.device)
        target = torch.from_numpy(label.to_numpy()).unsqueeze(0).to(self.device)

        # The merger leaves NaN where no chip reached; those pixels are not scored.
        reached = logits.isfinite().all(dim=1)
        target = target.masked_fill(~reached, self.ignore_index)

        return logits.nan_to_num(0.0), target

    def predict_step(self, batch: InputSample, batch_idx: int) -> torch.Tensor:
        """Return the logits of chips that may carry no label."""
        return self(**batch)
