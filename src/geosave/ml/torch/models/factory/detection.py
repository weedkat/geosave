"""Locate objects and return boxes, labels and scores per image."""

from typing import Any

from ..composition.builder import ModelBuilder
from ..composition.model import Model
from ..registry import DETECTION


def create_detection_model(
    *,
    architecture: str = "faster_rcnn",
    num_classes: int = 2,
    input_size: int = 224,
    pretrained: bool = False,
    in_channels: int = 3,
    architecture_args: dict[str, Any] | None = None,
) -> Model:
    """Locate objects and return boxes, labels and scores per image.

    Args:
        architecture: Registered detector. The built-in `faster_rcnn` (default) uses
            MobileNetV3 and random weights. See `list_models()`.
        input_size: Side of the square RGB chip in pixels.
        num_classes: Number of foreground classes, excluding background.
        pretrained: Load upstream weights if supported by the detector.
        in_channels: Input bands if supported by the detector.
        architecture_args: Constructor options for a complete architecture.
    """
    builder = ModelBuilder()

    architecture_cls = DETECTION[architecture]
    architecture_defaults: dict[str, Any] = {
        "in_channels": in_channels,
        "input_size": input_size,
        "pretrained": pretrained,
        "num_classes": num_classes,
    }
    architecture_args = {**architecture_defaults, **(architecture_args or {})}

    builder.add("detector", architecture_cls, **architecture_args)
    return builder.build()
