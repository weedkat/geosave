"""Supervised segmentation: per-pixel class logits trained on chips and their targets."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import torch
from lightning import LightningModule
from lightning.pytorch.cli import LRSchedulerCallable, OptimizerCallable
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from torch import nn

from geosave.ml.torch.metrics.base import has_updates
from geosave.ml.torch.metrics.segmentation import SegmentationMetrics
from geosave.ml.torch.model.chain.chain import ModelChain
from geosave.ml.torch.optim.param_groups import group_parameters

if TYPE_CHECKING:
    from .datamodule import SemSegDataModule


@dataclass
class EncoderDecoderConfig:
    """Settings for building a chain with an encoder, decoder and segmentation head.

    A field left at its default is not passed, so each module keeps its own
    default. `list_modules()` lists the registered modules and their arguments.

    Args:
        encoder: Registered encoder name, such as "dinov3".
        decoder: Registered decoder name, such as "dpt".
        encoder_weights: The encoder's `weights`; None keeps its default.
        pretrained: Load the encoder's upstream weights.
        in_channels: The encoder's input band count; None keeps its default.
        input_size: Chip side in pixels, for modules that take it; None keeps their defaults.
        encoder_args: Other encoder arguments, such as Prithvi's `bands`.
        decoder_args: Decoder arguments.

    Examples:
        >>> EncoderDecoderConfig("dinov3", "dpt", encoder_weights="vit_large_patch16_dinov3.sat493m", pretrained=True)
    """

    encoder: str
    decoder: str
    pretrained: bool = False
    in_channels: int | None = None
    input_size: int | None = None
    encoder_weights: str | None = None
    encoder_args: dict[str, Any] = field(default_factory=dict)
    decoder_args: dict[str, Any] = field(default_factory=dict)

    def build(self, num_classes: int) -> ModelChain:
        """Return the chain `encoder -> decoder -> segmentation head` with `num_classes` logit bands."""
        encoder_args = dict(self.encoder_args)
        if self.encoder_weights is not None:
            encoder_args["weights"] = self.encoder_weights
        if self.pretrained:
            encoder_args["pretrained"] = True
        if self.in_channels is not None:
            encoder_args["in_channels"] = self.in_channels

        config = {
            "encoder": {"name": self.encoder, "init_args": encoder_args},
            "decoder": {"name": self.decoder, "init_args": dict(self.decoder_args)},
            "head": {"name": "segmentation"},
        }

        return ModelChain.from_config(
            config, num_classes=num_classes, input_size=self.input_size
        )


class SemSegModule(LightningModule):
    """Train a model chain on chips of class IDs: tensors in, logits, loss and metrics out.

    ```text
    training_step     in   (pixels, context, target, chip_indexes): {input: (batch, band, y, x)}, {name: tensor}, (batch, y, x) class IDs
                      out  loss = criterion(model(...), target)
    validation_step   in   the same, the val chips in order, as the release cuts them
                      out  chip logits into a merger of the val chipper; a tile sample whose
                           last chip arrives is scored whole: val_loss and metrics
    test              alike, on the test tiles
    ```

    Each training batch must contain at least one labelled pixel.
    Each evaluation epoch uses the predictor's merger for chip logits.
    The Dataset supplies the full target when a source is complete.
    Model metrics precede the release's invalid masking and confidence thresholds.

    Args:
        model: An encoder and decoder configuration for segmentation, or a
            model chain built in Python, where a third-party model joins as
            a `ModuleSpec`.
        num_classes: Logit bands, one per class of the DataModule predictor's `class_map`.
        nodata: Class ID of target pixels without a class, as the DataModule
            marks them; the loss and metrics skip it.
        criterion: Loss class, called with `ignore_index=nodata`.
        optimizer: Optimizer class and arguments. Its arguments are the
            options of every parameter `param_groups` does not match.
        param_groups: Optimizer options by glob over parameter names, as
            `group_parameters` takes them.
        lr_scheduler: Scheduler class and arguments; None keeps the learning rate.
        metrics: Metric names, such as `iou_macro`; None selects the defaults.

    Attributes:
        model: The model chain.

    Examples:
        # LightningCLI YAML:
        model:
          class_path: geosave.ml.torch.tasks.segmentation.supervised.SemSegModule
          init_args:
            model:
              encoder: dinov3
              decoder: dpt
              encoder_weights: vit_large_patch16_dinov3.sat493m
              pretrained: true
              in_channels: 4
              input_size: 224
            num_classes: 2
            nodata: 255
            optimizer:
              class_path: torch.optim.AdamW
              init_args: {lr: 0.001}

        # Python:
        >>> module = SemSegModule(EncoderDecoderConfig("small_cnn", "unet", in_channels=4), num_classes=2, nodata=255)
        >>> trainer.fit(module, datamodule=data)

        # A third-party model, as the chain's one module:
        >>> unet = smp.Unet("resnet34", in_channels=4, classes=2)
        >>> chain = ModelChain(model=ModuleSpec(unet, inputs=("image",), outputs=("logits",)))
        >>> module = SemSegModule(chain, num_classes=2, nodata=255)
    """

    def __init__(
        self,
        model: EncoderDecoderConfig | ModelChain,
        num_classes: int,
        *,
        nodata: int,
        criterion: Callable[..., nn.Module] = nn.CrossEntropyLoss,
        optimizer: OptimizerCallable = torch.optim.AdamW,
        param_groups: list[dict[str, Any]] | None = None,
        lr_scheduler: LRSchedulerCallable | None = None,
        metrics: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        if nodata in range(num_classes):
            raise ValueError(f"nodata {nodata} is a class ID")
        if isinstance(model, EncoderDecoderConfig):
            model = model.build(num_classes)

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
        logits = self.model(**inputs)
        if not isinstance(logits, torch.Tensor) or not logits.is_floating_point():
            raise TypeError("segmentation requires one floating tensor of logits")

        pixels = inputs[self.model.pixel_inputs[0]]
        expected = (pixels.shape[0], self.num_classes, *pixels.shape[-2:])
        if logits.shape != expected:
            raise ValueError(
                f"expected logits shaped {expected}, got {tuple(logits.shape)}"
            )
        return logits

    def training_step(self, batch, batch_idx):
        pixels, context, target, _ = batch

        logits = self(**pixels, **context)
        loss = self.criterion(logits, target)

        self.train_metrics.update(logits, target)
        self.log("train_loss", loss, prog_bar=True)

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
        self.val_merger = data.predictor.create_merger(
            self.val_dataset.chipper, store=None
        )

    def validation_step(self, batch, batch_idx):
        pixels, context, _, chip_indexes = batch
        batch_logits = self(**pixels, **context).float().cpu().numpy()

        for chip_index, chip_logits in zip(
            chip_indexes.tolist(), batch_logits, strict=True
        ):
            source_index = self.val_merger.add(chip_index, chip_logits)
            if source_index is None:
                continue

            source_logits = torch.from_numpy(self.val_merger.merge(source_index))
            target = self.val_dataset.read_target(source_index)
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
        self.test_merger = data.predictor.create_merger(
            self.test_dataset.chipper, store=None
        )

    def test_step(self, batch, batch_idx):
        pixels, context, _, chip_indexes = batch
        batch_logits = self(**pixels, **context).float().cpu().numpy()

        for chip_index, chip_logits in zip(
            chip_indexes.tolist(), batch_logits, strict=True
        ):
            source_index = self.test_merger.add(chip_index, chip_logits)
            if source_index is None:
                continue

            source_logits = torch.from_numpy(self.test_merger.merge(source_index))
            target = self.test_dataset.read_target(source_index)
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
