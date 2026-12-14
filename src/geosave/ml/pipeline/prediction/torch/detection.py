"""Locate detections from overlapping chips on the original image grid."""

from dataclasses import asdict, replace

import geopandas as gpd
import pandas as pd
import torch
from shapely.geometry import Polygon
from torch.utils.data import DataLoader
from torchvision.ops import batched_nms, clip_boxes_to_image

from geosave.geodata.conventions import END_DATETIME, START_DATETIME
from geosave.geodata.raster.sampling.chipper import RasterChipper
from geosave.geodata.raster.sampling.layout import ChipSource
from geosave.geodata.raster.sampling.temporal import iter_samples
from geosave.geodata.raster.sampling.typing import Chipping, Sampling
from geosave.geodata.raster.utils.tensor import resolve_torch_dtype
from geosave.ml.pipeline.prediction.base import Predictor
from geosave.ml.pipeline.prediction.torch.dataset import ChipDataset
from geosave.ml.pipeline.typing import PipelineData
from geosave.ml.torch.model.chain.chain import ModelChain
from geosave.typing import NamedRasters, URLPath


class DetectionPredictor(Predictor):
    """Return a GeoDataFrame with one polygon per object in the input CRS.

    The model chain returns one dictionary per chip. Its tensors are
    `boxes` shaped (N, 4) in chip pixel edges (xmin, ymin, xmax, ymax),
    `labels` shaped (N,) with integer class IDs, and `scores` shaped (N,).
    The predictor removes duplicates separately per class and temporal sample.

    Args:
        class_map: Class IDs returned by the model mapped to names.
        chipping: Chip size, overlap and padding. Dense merge windows do
            not apply to boxes.
        sampling: How to group observations into temporal samples.
        score_threshold: Minimum score to retain a box.
        iou_threshold: Suppress lower-scored boxes of the same class above
            this intersection over union.
    """

    def __init__(
        self,
        class_map: dict[int, str],
        chipping: Chipping,
        sampling: Sampling | None = None,
        *,
        score_threshold: float = 0.0,
        iou_threshold: float = 0.5,
    ) -> None:
        if not class_map:
            raise ValueError("class_map needs at least one object class")
        if not 0 <= score_threshold <= 1 or not 0 <= iou_threshold <= 1:
            raise ValueError("score_threshold and iou_threshold must be in [0, 1]")

        self.class_map = class_map
        self.chipping = chipping
        self.sampling = sampling or Sampling()
        self.score_threshold = score_threshold
        self.iou_threshold = iou_threshold

    @torch.inference_mode()
    def __call__(
        self,
        data: PipelineData,
        model: ModelChain,
        *,
        device: str,
        dtype: str,
        batch_size: int,
        staging_folder: URLPath | None,
    ) -> PipelineData:
        """Predict objects from chips, collecting boxes one temporal sample at a time.

        Args:
            data: Prepared raster inputs.
            model: Chain returning boxes, labels and scores for each chip.
            device: Model device, or "auto" to use CUDA when available.
            dtype: Autocast precision. "float32" disables autocast.
            batch_size: Chips per model call.
            staging_folder: Unused. Boxes are collected in memory.
        """
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device).eval()
        autocast_dtype = resolve_torch_dtype(dtype)

        rasters = {name: data.rasters[name] for name in model.pixel_inputs}
        predictions = []
        for sample in iter_samples(rasters, **asdict(self.sampling)):
            chipper = RasterChipper[NamedRasters](
                sample,
                size=self.chipping.size,
                overlap=self.chipping.overlap,
                mode=self.chipping.mode,
                constant_value=self.chipping.constant_value,
            )
            dataset = ChipDataset(chipper, model.pixel_inputs, model.context_inputs)
            loader = DataLoader(dataset, batch_size=batch_size)

            boxes = []
            labels = []
            scores = []
            for pixels, context, indices in loader:
                inputs = {
                    name: tensor.to(device)
                    for name, tensor in {**pixels, **context}.items()
                }
                with torch.autocast(
                    torch.device(device).type,
                    dtype=autocast_dtype,
                    enabled=autocast_dtype != torch.float32,
                ):
                    detections = model(**inputs)

                if not isinstance(detections, list):
                    raise TypeError(
                        "detection requires a list of predictions, one per chip"
                    )
                for index, detection in zip(indices.tolist(), detections, strict=True):
                    location = chipper.locations[index]
                    offset = torch.tensor(
                        [location.left, location.top, location.left, location.top]
                    )
                    boxes.append(detection["boxes"].float().cpu() + offset)
                    labels.append(detection["labels"].cpu())
                    scores.append(detection["scores"].float().cpu())

            prediction = self.postprocess(
                torch.cat(boxes),
                torch.cat(labels),
                torch.cat(scores),
                chipper.sources[0],
            )
            predictions.append(prediction)

        if not predictions:
            raise ValueError("no temporal sample to detect objects in")

        return replace(data, prediction=pd.concat(predictions, ignore_index=True))

    def postprocess(
        self,
        boxes: torch.Tensor,
        labels: torch.Tensor,
        scores: torch.Tensor,
        source: ChipSource,
    ) -> gpd.GeoDataFrame:
        """Clip boxes, suppress overlapping detections and map all four corners.

        Args:
            boxes: CPU boxes in the original sample's pixel coordinates.
            labels: One model class ID per box.
            scores: One confidence score per box.
            source: Original grid and observation dates.
        """
        grid = source.geobox
        boxes = clip_boxes_to_image(boxes, (grid.height, grid.width))
        # A box entirely in padding has no area on the source grid.
        visible = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        keep = visible & (scores >= self.score_threshold)
        boxes, labels, scores = boxes[keep], labels[keep], scores[keep]
        selected = batched_nms(boxes, scores, labels, self.iou_threshold)

        polygons = []
        for xmin, ymin, xmax, ymax in boxes[selected].tolist():
            polygons.append(
                Polygon(
                    [
                        grid.transform * (xmin, ymin),
                        grid.transform * (xmax, ymin),
                        grid.transform * (xmax, ymax),
                        grid.transform * (xmin, ymax),
                    ]
                )
            )

        class_ids = labels[selected].numpy()
        prediction = gpd.GeoDataFrame(
            {
                "class_id": class_ids,
                "class_name": pd.Series(
                    [self.class_map[value] for value in class_ids], dtype="str"
                ),
                "score": scores[selected].numpy(),
            },
            geometry=polygons,
            crs=grid.crs,
        )
        if source.timespan is not None:
            prediction[START_DATETIME], prediction[END_DATETIME] = source.timespan
        return prediction
