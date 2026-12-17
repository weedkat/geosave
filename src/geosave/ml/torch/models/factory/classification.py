"""Predict one vector of class logits per image."""

from typing import Any

from ..composition.builder import ModelBuilder
from ..composition.model import Model
from ..registry import CLASSIFICATION, ENCODER, HEAD


def create_classification_model(
    *,
    architecture: str | None = None,
    encoder: str = "resnet18",
    num_classes: int = 2,
    pretrained: bool = False,
    encoder_weights: str | None = None,
    in_channels: int = 3,
    input_size: int | tuple[int, int] = 224,
    encoder_args: dict[str, Any] | None = None,
    head_args: dict[str, Any] | None = None,
    architecture_args: dict[str, Any] | None = None,
) -> Model:
    """Predict one vector of class logits per image.

    Args:
        architecture: Use a registered classification network instead of components.
            No complete classification networks ship with GeoSave. See `list_models()`.
        encoder: Feature extractor for a composed model. Choose `resnet18`
            (default), `dinov3`, `prithvi`, `prithvi_tl`, `clay` or `clay_tl`.
            Use `small_cnn` for tests. See `list_modules()` for registered components.
        pretrained: Load upstream weights for the encoder or complete architecture.
        encoder_weights: Encoder checkpoint identifier.
        in_channels: Number of input bands. The default encoder takes three.
        input_size: Chip side or (height, width) in pixels. The default encoder uses 224.
        num_classes: Number of classes. Defaults to two.
        encoder_args: Additional encoder arguments, such as Prithvi bands.
        head_args: Output layer options such as dropout.
        architecture_args: Constructor options for a complete architecture.
    """
    builder = ModelBuilder()

    if architecture is not None:
        architecture_cls = CLASSIFICATION[architecture]
        architecture_defaults: dict[str, Any] = {
            "in_channels": in_channels,
            "input_size": input_size,
            "pretrained": pretrained,
            "num_classes": num_classes,
        }
        architecture_args = {**architecture_defaults, **(architecture_args or {})}

        builder.add("model", architecture_cls, **architecture_args)
        return builder.build()

    if architecture_args:
        raise ValueError("architecture_args requires architecture")

    encoder_cls = ENCODER[encoder]
    head_cls = HEAD["classification"]

    encoder_defaults: dict[str, Any] = {
        "in_channels": in_channels,
        "input_size": input_size,
        "pretrained": pretrained,
    }
    if encoder_weights is not None:
        encoder_defaults["weights"] = encoder_weights

    encoder_args = {**encoder_defaults, **(encoder_args or {})}
    head_args = {"num_classes": num_classes, **(head_args or {})}

    builder.add("encoder", encoder_cls, **encoder_args)
    builder.add("head", head_cls, **head_args)
    return builder.build()
