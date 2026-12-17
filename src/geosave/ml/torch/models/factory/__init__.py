"""Dispatch PyTorch model construction to the requested prediction task."""

from typing import Any, Literal, overload

from ..composition.model import Model
from .classification import create_classification_model
from .detection import create_detection_model
from .regression import create_regression_model
from .segmentation import create_segmentation_model

Task = Literal["segmentation", "classification", "regression", "detection"]


@overload
def create_torch_model(
    task: Literal["segmentation"],
    *,
    architecture: str | None = None,
    encoder: str = "resnet18",
    decoder: str = "unet",
    num_classes: int = 2,
    pretrained: bool = False,
    encoder_weights: str | None = None,
    in_channels: int = 3,
    input_size: int | tuple[int, int] = 224,
    encoder_args: dict[str, Any] | None = None,
    decoder_args: dict[str, Any] | None = None,
    head_args: dict[str, Any] | None = None,
    architecture_args: dict[str, Any] | None = None,
) -> Model:
    """Predict one logit band per class on the input grid.

    Args:
        task: Select segmentation.
        architecture: Use a registered segmentation network instead of components.
            No complete segmentation networks ship with GeoSave. See `list_models()`.
        encoder: Feature extractor for a composed model. Choose `resnet18`
            (default), `dinov3`, `prithvi`, `prithvi_tl`, `clay` or `clay_tl`.
            Use `small_cnn` for tests. See `list_modules()` for registered components.
        decoder: Use `unet` (default) or `dpt` with a transformer that
            supplies prefix tokens.
        encoder_weights: Variant name from `geosave.ml.torch.list_encoder_weights(encoder)`.
            Omit to use the selected encoder's default.
        pretrained: Load pretrained parameters when available.
        in_channels: Number of input bands. The default encoder takes three.
        input_size: Chip side or (height, width) in pixels. The default encoder uses 224.
        num_classes: Number of classes. Defaults to two.
    """
    ...


@overload
def create_torch_model(
    task: Literal["classification"],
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
        task: Select classification.
        architecture: Use a registered classification network instead of components.
            No complete classification networks ship with GeoSave. See `list_models()`.
        encoder: Feature extractor for a composed model. Choose `resnet18`
            (default), `dinov3`, `prithvi`, `prithvi_tl`, `clay` or `clay_tl`.
            Use `small_cnn` for tests. See `list_modules()` for registered components.
        encoder_weights: Variant name from `geosave.ml.torch.list_encoder_weights(encoder)`.
            Omit to use the selected encoder's default.
        pretrained: Load pretrained parameters when available.
        in_channels: Number of input bands. The default encoder takes three.
        input_size: Chip side or (height, width) in pixels. The default encoder uses 224.
        num_classes: Number of classes. Defaults to two.
    """
    ...


@overload
def create_torch_model(
    task: Literal["regression"],
    *,
    architecture: str | None = None,
    encoder: str = "resnet18",
    decoder: str = "unet",
    out_channels: int = 1,
    pretrained: bool = False,
    encoder_weights: str | None = None,
    in_channels: int | None = None,
    input_size: int | tuple[int, int] = 224,
    encoder_args: dict[str, Any] | None = None,
    decoder_args: dict[str, Any] | None = None,
    head_args: dict[str, Any] | None = None,
    architecture_args: dict[str, Any] | None = None,
) -> Model:
    """Predict one continuous map per output channel.

    Args:
        task: Select regression.
        architecture: Use a complete regression network and ignore component
            settings. The built-in `ibm_granite_biomass` takes six HLS S30 bands
            and predicts one fixed output, `biomass`. See `list_models()`.
        encoder: Feature extractor for a composed model. Choose `resnet18`
            (default), `dinov3`, `prithvi`, `prithvi_tl`, `clay` or `clay_tl`.
            Use `small_cnn` for tests. See `list_modules()` for registered components.
        decoder: Use `unet` (default) or `dpt` with a transformer that
            supplies prefix tokens.
        encoder_weights: Variant name from `geosave.ml.torch.list_encoder_weights(encoder)`.
            Omit to use the selected encoder's default.
        pretrained: Load pretrained parameters when available.
        in_channels: Number of input bands. Defaults to three for the encoder
            or the complete architecture’s own band count.
        input_size: Chip side or (height, width) in pixels. The default encoder uses 224.
        out_channels: Number of regression maps per image. Defaults to 1.
            Match the number of targets in the DataModule. Granite supports
            one output channel.
    """
    ...


@overload
def create_torch_model(
    task: Literal["detection"],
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
        task: Select detection.
        pretrained: Load upstream weights if the detector supports it.
        in_channels: Input bands if the detector supports it.
        architecture: Defaults to faster_rcnn with random weights. Call eval() for predictions.
        input_size: Side of the square RGB chip in pixels.
        num_classes: Number of foreground classes, excluding background.
    """
    ...


def create_torch_model(task: Task, **kwargs: Any) -> Model:
    """Create a PyTorch model for a prediction task.

    Segmentation and regression use ResNet-18 with a U-Net decoder by
    default. Classification pools the encoder features. Detection uses
    Faster R-CNN on RGB chips. All defaults work without downloading weights.

    Args:
        task: One of `segmentation`, `classification`, `regression` or `detection`.
        **kwargs: Keyword arguments for the selected task factory.
            See `create_segmentation_model`, `create_classification_model`,
            `create_regression_model` and `create_detection_model`.

    See Also:
        `geosave.ml.torch.list_encoder_weights` lists valid `encoder_weights`
        values and the default for each encoder.

    Returns:
        A `Model` with named inputs and a serializable configuration.

    Examples:
        >>> import geosave as gs
        >>> model = gs.create_torch_model("segmentation", in_channels=4, num_classes=9)
        >>> classifier = gs.create_torch_model("classification")
        >>> regressor = gs.create_torch_model("regression", out_channels=1)
        >>> detector = gs.create_torch_model("detection", num_classes=3)
    """
    match task:
        case "segmentation":
            return create_segmentation_model(**kwargs)
        case "classification":
            return create_classification_model(**kwargs)
        case "regression":
            return create_regression_model(**kwargs)
        case "detection":
            return create_detection_model(**kwargs)
        case _:
            raise ValueError(f"Unknown prediction task {task!r}")
