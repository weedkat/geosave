"""Object detection on prepared RGB chips."""

import torch

from geosave.geodata.raster.torch.geotensor import GeoTensor
from geosave.ml.torch.models.module import Module
from geosave.ml.torch.models.registry import DETECTION


@DETECTION.register("faster_rcnn")
class FasterRCNN(Module):
    """Faster R-CNN with a MobileNetV3 backbone and zero-based class IDs.

    Args:
        num_classes: Number of foreground classes. Torchvision reserves one
            additional class for background.
        input_size: Side of the square chip passed to the detector, in pixels.
        in_channels: Three input bands for the RGB backbone.

    Raises:
        ValueError: The input does not have three channels.
    """

    in_keys = ["image"]
    out_keys = ["detections"]

    def __init__(
        self, num_classes: int = 2, input_size: int = 224, *, in_channels: int = 3
    ) -> None:
        super().__init__()
        if in_channels != 3:
            raise ValueError("Faster R-CNN requires in_channels=3 for RGB inputs")

        from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn

        self.network = fasterrcnn_mobilenet_v3_large_fpn(
            weights=None,
            weights_backbone=None,
            num_classes=num_classes + 1,
            min_size=input_size,
            max_size=input_size,
        )

    def forward(self, image: torch.Tensor | GeoTensor) -> list[dict[str, torch.Tensor]]:
        """Predict boxes, zero-based labels and scores for each RGB chip in evaluation mode."""
        if isinstance(image, GeoTensor):
            image = image.tensor

        chips = list(image)
        predictions = self.network(chips)
        for item in predictions:
            item["labels"] = item["labels"] - 1
        return predictions

    def losses(
        self, image: torch.Tensor, targets: list[dict[str, torch.Tensor]]
    ) -> dict[str, torch.Tensor]:
        """Return losses for (B, 3, H, W) chips and boxes with zero-based labels."""
        annotations = [{**target, "labels": target["labels"] + 1} for target in targets]
        return self.network(list(image), annotations)
