"""Classify each complete temporal group at its original spatial extent."""

from collections.abc import Sequence
from itertools import batched
from typing import Literal, Self

import geopandas as gpd
import torch
import xarray as xr
from dask.base import compute
from odc.geo.geom import BoundingBox
from pydantic import (
    Field,
    ValidatorFunctionWrapHandler,
    field_validator,
    model_validator,
)
from tensordict import TensorDict
from upath import UPath

from geosave.geodata.conventions import END_DATETIME, START_DATETIME
from geosave.geodata.raster.products.base import RasterProduct
from geosave.geodata.raster.xarray.transforms.temporal_windows import (
    iter_temporal_windows,
)
from geosave.geodata.raster.xarray.utils.grid import common_geobox
from geosave.geodata.region.geocode import search_places
from geosave.geodata.region.region import GeoRegion
from geosave.ml.pipeline.preprocessing.raster.base import RasterStep, preprocess_rasters
from geosave.ml.pipeline.staging import stage_rasters
from geosave.ml.pipeline.typing import PipelineInput, PipelineOutput
from geosave.ml.torch.models.module import Module
from geosave.ml.torch.pipelines.base import (
    TorchPipeline,
    group_timespan,
    resolve_torch_dtype,
)
from geosave.typing import Freq, NamedRasters, Raster, URLPath
from geosave.utils.timespan import SomeTimespan, Timespan


class ClassificationInput(PipelineInput):
    """Supply rasters, a region, a bounding box or a place for classification."""

    region: GeoRegion | None = Field(
        default=None, description="Area with its own dates."
    )
    bbox: BoundingBox | tuple[float, float, float, float] | None = Field(
        default=None,
        description="WGS84 (west, south, east, north) or a bounding box with a CRS.",
    )
    place: str | None = Field(
        default=None, description="Place name that resolves to a single boundary."
    )
    timespan: SomeTimespan | None = Field(
        default=None, description="Dates to acquire for bbox or place."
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
        if value is not None and not isinstance(value, Raster) and not value:
            raise ValueError("Supply at least one named raster.")
        return value

    @model_validator(mode="after")
    def _check_source(self) -> Self:
        sources = (self.region, self.bbox, self.place, self.rasters)
        if sum(source is not None for source in sources) != 1:
            raise ValueError(
                "Provide exactly one of 'region', 'bbox', 'place' or 'rasters'."
            )

        if self.place is not None and not self.place.strip():
            raise ValueError("Provide a nonempty place name.")

        if self.timespan is not None:
            if self.bbox is None and self.place is None:
                raise ValueError("Use 'timespan' only with 'bbox' or 'place'.")
            # Reject invalid dates before a place lookup can make a network request.
            Timespan.parse(self.timespan)

        return self

    def to_region(self) -> GeoRegion:
        """Resolve the requested area and dates without acquiring imagery.

        A place name triggers a search through `gs.search_places` and must
        match a single polygon or multipolygon. A supplied region passes
        through unchanged.

        Returns:
            The region to pass to the configured products.

        Raises:
            ValueError: The request supplies rasters, the bounds are invalid,
                or the place does not identify a single area.
        """
        if self.region is not None:
            return self.region
        if self.bbox is not None:
            return GeoRegion.from_bbox(self.bbox, timespan=self.timespan)
        if self.place is None:
            raise ValueError("Supplied rasters have no requested acquisition region.")

        places = search_places(self.place)
        if places.empty:
            raise ValueError(f"No place found for {self.place!r}.")
        if len(places) > 1:
            raise ValueError(
                f"Multiple places match {self.place!r}. Choose a boundary with "
                "gs.search_places() and pass it as 'region'."
            )

        region = places.iloc[0].gs.region
        if region.extent.geom_type not in ("Polygon", "MultiPolygon"):
            raise ValueError(
                f"{self.place!r} has no area boundary. Supply 'bbox' or 'region'."
            )
        return region.set_time(self.timespan)


class ClassificationOutput(PipelineOutput):
    """Classified footprints for the observed temporal groups."""

    classifications: gpd.GeoDataFrame

    def to_geoparquet(self, destination: URLPath, *, overwrite: bool = False) -> UPath:
        """Write classified footprints to GeoParquet and return the file path.

        Args:
            destination: File ending in `.parquet` or `.geoparquet`.
            overwrite: Replace an existing file.

        Returns:
            Path to the saved GeoParquet file.
        """
        return self.classifications.gs.to_geoparquet(destination, overwrite=overwrite)


class ClassificationPipeline(TorchPipeline[ClassificationInput, ClassificationOutput]):
    """Predict one class and its probability for each whole image or time series.

    The prediction GeoDataFrame has one polygon per temporal group in the
    input CRS. Each row holds `class_id`, `class_name` and `confidence`.
    Dated inputs also supply `start_datetime` and `end_datetime`.

    Args:
        model: Trained model operating on prepared inputs.
        preprocessing: Ordered preparation of named rasters.
        source_keys: Required raster names before preprocessing. Training supplies
            its raster columns. Otherwise the configured product names apply.
        products: Products keyed by source name for regional prediction.
        class_map: Consecutive class IDs from zero mapped to class names.
        temporal_freq: Calendar bucket frequency, daily ("D") by default.
            Use "MS" for calendar months.
        temporal_size: Consecutive buckets per group (default 1). Set to 3 with
            `temporal_freq="MS"` for a three-month window.
        temporal_stride: Buckets between window starts. Defaults to 1.
        temporal_keep: Which observation to keep per raster in each bucket,
            "first" or "last" (default).
        temporal_missing: If any time series lacks an observation in a bucket,
            skip the window ("skip", default) or raise an error ("raise").

    Examples:
        >>> pipeline = ClassificationPipeline(model, class_map={0: "forest", 1: "cropland"})
    """

    input_type = ClassificationInput
    output_type = ClassificationOutput

    def __init__(
        self,
        model: Module,
        *,
        class_map: dict[int, str],
        preprocessing: Sequence[RasterStep] | None = None,
        source_keys: list[str] | None = None,
        products: dict[str, RasterProduct] | None = None,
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

        if source_keys is not None and (
            not source_keys or len(set(source_keys)) != len(source_keys)
        ):
            raise ValueError("source_keys must contain one or more unique names.")

        self.model = model
        self.source_keys = source_keys
        self.products: dict[str, RasterProduct] = (
            products if products is not None else {}
        )
        self.preprocessing = list(preprocessing or [])

        self.class_map = class_map
        self.temporal_freq = temporal_freq
        self.temporal_size = temporal_size
        self.temporal_stride = temporal_stride
        self.temporal_keep: Literal["first", "last"] = temporal_keep
        self.temporal_missing: Literal["skip", "raise"] = temporal_missing

    def __repr__(self) -> str:
        lines = [super().__repr__()]
        if self.source_keys:
            lines.append(f"Source rasters: {', '.join(self.source_keys)}")
        if self.products:
            lines.append("Products")
            for name, product in self.products.items():
                lines.append(f"    {name} · {type(product).__name__}")
        else:
            lines.append("Local rasters only (no products configured)")

        lines.append("Preprocessing")
        for step in self.preprocessing:
            lines.append(f"    {type(step).__name__}")
        lines.append(f"Model        {type(self.model).__name__}")
        return "\n".join(lines)

    def __call__(
        self,
        *,
        rasters: Raster | NamedRasters | None = None,
        region: GeoRegion | None = None,
        bbox: BoundingBox | tuple[float, float, float, float] | None = None,
        place: str | None = None,
        timespan: SomeTimespan | None = None,
        device: str = "auto",
        dtype: str = "float32",
        batch_size: int = 8,
        staging_folder: URLPath | None = None,
    ) -> ClassificationOutput:
        """Predict class scores for each temporal group.

        Supply exactly one of `rasters`, `region`, `bbox` or `place`.

        Args:
            rasters: Named observations or a single raster for one known source.
            region: Area and dates for product acquisition.
            bbox: WGS84 (west, south, east, north) or a box with a CRS.
            place: Place name that resolves to a single boundary.
            timespan: Acquisition dates for `bbox` or `place`.
            device: Inference device or `"auto"` for automatic selection.
            dtype: Floating-point precision for inference.
            batch_size: Maximum number of samples per model call.
            staging_folder: Directory for intermediate data.

        Returns:
            The validated classification output.
        """
        data = ClassificationInput(
            rasters=rasters, region=region, bbox=bbox, place=place, timespan=timespan
        )

        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")

        observations = self.ingest(data=data, staging_folder=staging_folder)
        prepared = self.preprocess(rasters=observations)

        return self.predict(
            rasters=prepared,
            device=device,
            dtype=dtype,
            batch_size=batch_size,
            staging_folder=staging_folder,
        )

    def ingest(
        self, *, data: ClassificationInput, staging_folder: URLPath | None = None
    ) -> NamedRasters:
        """Return named observations before preprocessing.

        Args:
            data: Validated classification input. Supplied rasters skip acquisition.
            staging_folder: Stage acquired products in `rasters.zarr` and reopen
                them lazily. Omit to load acquired observations into memory.

        Returns:
            The supplied rasters or one Dataset per configured product.

        Raises:
            ValueError: A single raster has no unique source or regional
                acquisition has no products.
            KeyError: A required source is missing.
            TypeError: A product returned something other than a Dataset.
            FileExistsError: The staging store already exists.
        """
        source_keys = self.source_keys or list(self.products)
        if isinstance(data.rasters, Raster):
            if not source_keys and not self.preprocessing:
                source_keys = self.model.required_in_keys
            if len(source_keys) != 1:
                raise ValueError(
                    "A single raster requires one known source. "
                    f"Supply named rasters or configure source_keys. Got {source_keys}."
                )
            return {source_keys[0]: data.rasters}

        if data.rasters is None and not self.products:
            raise ValueError("Regional prediction requires configured products.")

        sources = self.products if data.rasters is None else data.rasters
        missing = [key for key in source_keys if key not in sources]
        if missing:
            raise KeyError(
                f"Missing raster sources {missing}. Available: {list(sources)}."
            )
        if data.rasters is not None:
            return data.rasters

        region = data.to_region()
        rasters = {}
        for name, product in self.products.items():
            scene = product.load(region)
            if not isinstance(scene, xr.Dataset):
                raise TypeError(f"Product {name!r} must return a Dataset.")
            rasters[name] = scene

        if staging_folder is not None:
            return stage_rasters(rasters, staging_folder)

        return compute(rasters)[0]

    def preprocess(self, rasters: NamedRasters) -> NamedRasters:
        """Apply the model's ordered preprocessing steps.

        Args:
            rasters: Observations keyed by source name.

        Returns:
            The final raster mapping, including any masks and intermediate keys.
        """
        return preprocess_rasters(rasters=rasters, steps=self.preprocessing)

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
        raster_keys = self.model.required_in_keys
        missing = [key for key in raster_keys if key not in rasters]
        if missing:
            raise KeyError(
                f"Missing model raster inputs {missing} after preprocessing. "
                f"Available rasters: {list(rasters)}."
            )

        rasters = {key: rasters[key] for key in raster_keys}
        # One footprint per prediction needs every input on one grid.
        common_geobox(rasters)

        groups = list(
            iter_temporal_windows(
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

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        target_device = torch.device(device)
        precision = resolve_torch_dtype(dtype)
        self.model.to(target_device).eval()

        outputs = []
        for batch in batched(groups, batch_size):
            loaded = compute(*batch)

            samples = []
            for group in loaded:
                images = {
                    name: scene.to_dataarray("band").gs.to_tensor().float()
                    for name, scene in group.items()
                }
                samples.append(TensorDict(images))
            inputs = TensorDict.stack(samples).to(target_device)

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
        self, logits: torch.Tensor, groups: Sequence[NamedRasters]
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
        grid = next(iter(groups[0].values())).gs.geobox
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
