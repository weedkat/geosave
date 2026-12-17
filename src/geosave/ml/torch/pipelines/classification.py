"""Classify each complete temporal group at its original spatial extent."""

from itertools import batched
from typing import Literal, Self

import geopandas as gpd
import torch
from dask.base import compute
from pydantic import (
    Field,
    ValidatorFunctionWrapHandler,
    field_validator,
    model_validator,
)

from geosave.geodata.conventions import END_DATETIME, START_DATETIME
from geosave.geodata.raster.sampling.temporal import group_timespan, iter_temporal
from geosave.geodata.raster.utils.rasters import get_shared_grid
from geosave.geodata.raster.utils.tensor import resolve_torch_dtype
from geosave.geodata.region.region import GeoRegion
from geosave.geodata.utils.datetime import Freq
from geosave.ml.pipeline.base import BasePipeline
from geosave.ml.pipeline.ingestion.raster.base import RasterIngestor
from geosave.ml.pipeline.prediction.classification import ClassificationOutput
from geosave.ml.pipeline.preprocessing.raster.base import RasterPreprocessor
from geosave.ml.pipeline.typing import PipelineInput
from geosave.ml.pipeline.utils import dispatch
from geosave.ml.torch.models.composition.model import Model
from geosave.ml.torch.pipelines.utils import collate_inputs, resolve_device
from geosave.typing import NamedRasters, Raster, URLPath


class ClassificationInput(PipelineInput):
    """Provide exactly one of region or rasters for classification."""

    region: GeoRegion | None = Field(
        default=None, description="Area and dates to acquire."
    )
    rasters: Raster | NamedRasters | None = Field(
        default=None, description="A raster or named observations."
    )

    @field_validator("rasters", mode="wrap")
    @classmethod
    def _validate_rasters(
        cls, value: Raster | NamedRasters | None, validate: ValidatorFunctionWrapHandler
    ) -> Raster | NamedRasters | None:
        # Validate each raster without copying the caller's mapping.
        validate(value)
        return value

    @model_validator(mode="after")
    def _check_source(self) -> Self:
        if (self.region is None) == (self.rasters is None):
            raise ValueError("Provide exactly one of 'region' or 'rasters'.")
        return self


class ClassificationPipeline(BasePipeline[ClassificationInput, ClassificationOutput]):
    """Predict one class and its probability for each whole image or time series.

    The prediction GeoDataFrame has one polygon per temporal group in the
    input CRS. Each row holds `class_id`, `class_name` and `confidence`.
    Dated inputs also supply `start_datetime` and `end_datetime`.

    Args:
        model: Trained model operating on prepared inputs.
        preprocessor: Ordered preparation of named rasters.
        ingestor: Products available for regional predictions.
        class_map: Consecutive class IDs from zero mapped to class names.
        temporal_freq: Calendar bucket frequency, daily ("D") by default.
            Use "MS" for calendar months.
        temporal_size: Consecutive buckets per group (default 1). Set to 3 with
            `temporal_freq="MS"` for a three-month window.
        temporal_stride: Buckets between window starts. Defaults to 1.
        temporal_keep: Which observation to keep per raster in each bucket,
            "first" or "last" (default).
        temporal_missing: Skip windows missing any dated input in any
            bucket ("skip", default) or raise an error ("raise").

    Examples:
        >>> pipeline = ClassificationPipeline(model, class_map={0: "forest", 1: "cropland"})
    """

    def __init__(
        self,
        model: Model,
        *,
        class_map: dict[int, str],
        preprocessor: RasterPreprocessor | None = None,
        ingestor: RasterIngestor | None = None,
        temporal_freq: Freq = "D",
        temporal_size: int = 1,
        temporal_stride: int = 1,
        temporal_keep: Literal["first", "last"] = "last",
        temporal_missing: Literal["skip", "raise"] = "skip",
    ) -> None:
        if len(class_map) < 2 or set(class_map) != set(range(len(class_map))):
            raise ValueError(
                "class_map needs at least two consecutive class IDs from 0"
            )

        self.model = model
        self.ingestor = ingestor
        self.preprocessor = (
            preprocessor if preprocessor is not None else RasterPreprocessor()
        )

        self.class_map = class_map
        self.temporal_freq = temporal_freq
        self.temporal_size = temporal_size
        self.temporal_stride = temporal_stride
        self.temporal_keep: Literal["first", "last"] = temporal_keep
        self.temporal_missing: Literal["skip", "raise"] = temporal_missing

    @property
    def raster_sources(self) -> dict[str, dict[str, str | None]]:
        """Return external keys and bands mapped to their optional fallback sources."""
        sources = self.preprocessor.raster_sources()
        if sources:
            return sources
        products = self.ingestor.products if self.ingestor is not None else {}
        return {name: {} for name in products or ("image",)}

    def __repr__(self) -> str:
        lines = [super().__repr__()]
        if self.ingestor is not None:
            lines.append(type(self.ingestor).__name__)
            for name, product in self.ingestor.products.items():
                lines.append(
                    f"    {name} · {type(product).__name__}    {', '.join(product.bands)}"
                )
        else:
            lines.append("Local rasters only (no ingestor configured)")

        lines.append(type(self.preprocessor).__name__)
        for step in self.preprocessor.steps:
            lines.append(
                f"    {type(step).__name__}    {', '.join(step.in_keys)} → {', '.join(step.out_keys)}"
            )
        for source, target in (self.preprocessor.outputs or {}).items():
            lines.append(f"    {source} → {target}")
        lines.append(f"Model        {type(self.model).__name__}")
        return "\n".join(lines)

    def prepare(
        self, data: ClassificationInput, *, staging_folder: URLPath | None = None
    ) -> NamedRasters:
        """Acquire a region or normalize supplied rasters and apply preprocessing."""
        if data.region is not None:
            if self.ingestor is None:
                raise ValueError("Regional prediction requires an ingestor.")
            rasters = self.ingestor(data.region).materialize(staging_folder)
        elif isinstance(data.rasters, Raster):
            names = tuple(self.raster_sources)
            if names != ("image",):
                raise ValueError(
                    f"A bare raster supplies 'image'. Pass a mapping with source keys {names}."
                )
            rasters = {"image": data.rasters}
        else:
            assert data.rasters is not None
            rasters = data.rasters

        return self.preprocessor(rasters)

    @dispatch
    def __call__(
        self,
        data: ClassificationInput,
        *,
        device: str = "auto",
        dtype: str = "float32",
        batch_size: int = 8,
        staging_folder: URLPath | None = None,
    ) -> ClassificationOutput:
        """Predict from a typed input or its fields as keywords."""
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")

        prepared = self.prepare(data, staging_folder=staging_folder)
        return self.predict(
            prepared,
            device=device,
            dtype=dtype,
            batch_size=batch_size,
            staging_folder=staging_folder,
        )

    @torch.inference_mode()
    def predict(
        self,
        rasters: NamedRasters,
        *,
        device: str = "auto",
        dtype: str = "float32",
        batch_size: int = 8,
        staging_folder: URLPath | None = None,
    ) -> ClassificationOutput:
        """Classify complete groups in batches.

        Args:
            rasters: Prepared rasters keyed by model input name.
            device: Inference device.
            dtype: Floating-point precision.
            batch_size: Temporal groups per model call.
            staging_folder: Unused for footprint classification.
        """
        context_readers = self.model.context
        get_shared_grid(rasters)
        groups = list(
            iter_temporal(
                rasters,
                freq=self.temporal_freq,
                size=self.temporal_size,
                stride=self.temporal_stride,
                keep=self.temporal_keep,
                missing=self.temporal_missing,
            )
        )
        if not groups:
            raise ValueError("no temporal group to classify")

        target_device = resolve_device(device)
        precision = resolve_torch_dtype(dtype)
        self.model.to(target_device).eval()

        outputs = []
        for batch in batched(groups, batch_size):
            samples = compute(*batch)
            inputs = collate_inputs(samples, context_readers, target_device)

            with torch.autocast(
                target_device.type, dtype=precision, enabled=precision != torch.float32
            ):
                logits = self.model(**inputs)

            self._validate_logits(logits, len(batch))
            outputs.append(logits.float().cpu())

        return self.postprocess(torch.cat(outputs), groups)

    def _validate_logits(self, logits: torch.Tensor, batch_size: int) -> None:
        if not isinstance(logits, torch.Tensor) or not logits.is_floating_point():
            raise TypeError("classification requires one floating tensor of logits")
        expected = (batch_size, len(self.class_map))
        if logits.shape != expected:
            raise ValueError(
                f"expected logits shaped {expected}, got {tuple(logits.shape)}"
            )

    def postprocess(
        self, logits: torch.Tensor, groups: list[NamedRasters]
    ) -> ClassificationOutput:
        """Attach each predicted class to its full grid footprint and dates.

        Args:
            logits: CPU class scores shaped `(group, class)`.
            groups: The corresponding model inputs in prediction order.
        """
        if not logits.isfinite().all():
            raise ValueError(
                "classification requires finite logits. Check the input pixels."
            )

        confidence, class_ids = logits.softmax(dim=1).max(dim=1)
        # Temporal grouping keeps the prepared input grid across dates.
        grid = get_shared_grid(groups[0])
        footprint = grid.extent.geom
        rows = []
        for group, class_id, probability in zip(
            groups, class_ids.tolist(), confidence.tolist(), strict=True
        ):
            row = {
                "geometry": footprint,
                "class_id": class_id,
                "class_name": self.class_map[class_id],
                "confidence": probability,
            }

            span = group_timespan(group)
            if span is not None:
                row[START_DATETIME], row[END_DATETIME] = span
            rows.append(row)

        classifications = gpd.GeoDataFrame(rows, geometry="geometry", crs=grid.crs)
        return ClassificationOutput(classifications=classifications)
