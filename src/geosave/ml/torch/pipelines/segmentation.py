"""Semantic segmentation and change detection on the source grid."""

from collections.abc import Sequence
from typing import Literal, Self

import numpy as np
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

from geosave.geodata.io.storage import create_upath
from geosave.geodata.raster.products.base import RasterProduct
from geosave.geodata.raster.xarray.transforms.temporal_windows import (
    concat_temporal_windows,
    iter_temporal_windows,
)
from geosave.geodata.region.geocode import search_places
from geosave.geodata.region.region import GeoRegion
from geosave.ml.pipeline.preprocessing.raster.base import RasterStep, preprocess_rasters
from geosave.ml.pipeline.staging import stage_rasters
from geosave.ml.pipeline.typing import PipelineInput, PipelineOutput
from geosave.ml.torch.models.module import Module
from geosave.ml.torch.pipelines.base import (
    TorchPipeline,
    group_timespan,
    predict_rasters,
)
from geosave.typing import (
    DataArray,
    Freq,
    MergeWindow,
    NamedRasters,
    Padding,
    Raster,
    URLPath,
    typed,
)
from geosave.utils.timespan import SomeTimespan, Timespan


class SegmentationInput(PipelineInput):
    """Supply rasters, a region, a bounding box or a place for segmentation."""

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


class SegmentationOutput(PipelineOutput):
    """Merged class logits and the legend for interpreting their bands.

    Attributes:
        logits: Float32 scores shaped `(time, band, y, x)` or `(band, y, x)`.
        class_map: Class names by zero-based band position.
        nodata: Value for missing or low-confidence predictions.
        color_map: Optional colours by class ID.
        thresholds: Minimum winning probability per class, resolved by the
            pipeline. None keeps every valid winner.
    """

    logits: DataArray
    class_map: dict[int, str]
    nodata: int
    color_map: dict[int, str] | None = None
    thresholds: dict[int, float] | None = None

    @model_validator(mode="after")
    def _check_bands(self) -> Self:
        bands = self.logits.sizes.get("band")
        if bands is None or bands != len(self.class_map):
            raise ValueError(
                f"the model returns {bands} logit bands, "
                f"but class_map has {len(self.class_map)} classes"
            )
        if set(self.class_map) != set(range(bands)):
            raise ValueError("class_map must use consecutive class IDs starting at 0")
        if (
            self.thresholds is not None
            and self.thresholds.keys() != self.class_map.keys()
        ):
            raise ValueError("thresholds must have one cutoff per class")
        return self

    @property
    def class_ids(self) -> DataArray:
        """Return the winning class on each pixel with its legend and nodata."""
        dtype = np.result_type(
            np.min_scalar_type(len(self.class_map) - 1),
            np.min_scalar_type(self.nodata),
        )
        winners = self.logits.argmax("band", skipna=False)
        if self.thresholds is None:
            valid = self.logits.notnull().all("band")
        else:
            confidence = self.confidence
            cutoffs = np.array(
                [self.thresholds[i] for i in range(len(self.class_map))],
                dtype=confidence.dtype,
            )
            minimum = xr.apply_ufunc(
                cutoffs.take,
                winners,
                dask="parallelized",
                output_dtypes=[confidence.dtype],
            )
            valid = confidence >= minimum
        class_ids = winners.where(valid, self.nodata).astype(dtype)
        class_ids.gs.nodata = self.nodata
        class_ids.gs.class_map = self.class_map
        class_ids.gs.color_map = self.color_map
        return class_ids.rename("class_id")

    def _softmax_weights(self) -> DataArray:
        shifted = self.logits - self.logits.max("band", skipna=False)
        return xr.ufuncs.exp(shifted)

    @property
    def probabilities(self) -> DataArray:
        """Return softmax probabilities in class ID order."""
        weights = self._softmax_weights()
        probabilities = weights / weights.sum("band", skipna=False)
        bands = [f"probability_{i}" for i in range(len(self.class_map))]
        return probabilities.assign_coords(band=bands).rename("probabilities")

    @property
    def confidence(self) -> DataArray:
        """Return the winning probability per pixel."""
        # Subtracting the maximum makes the winning weight exp(0) = 1.
        total = self._softmax_weights().sum("band", skipna=False)
        return (1.0 / total).rename("confidence")


class SegmentationPipeline(TorchPipeline[SegmentationInput, SegmentationOutput]):
    """Predict semantic segmentation logits on the source grid.

    Each temporal group produces one band per class. The output derives
    class IDs, confidence and probabilities from the merged logits on demand.

    Args:
        model: Trained model operating on prepared inputs.
        preprocessing: Ordered preparation of named rasters.
        source_keys: Required raster names before preprocessing. Training supplies
            its raster columns. Otherwise the configured product names apply.
        products: Products keyed by source name for regional prediction.
        class_map: Class value to name, one per logit band: logit band `i`
            is class value `i`.
        temporal_freq: Calendar bucket frequency, daily ("D") by default.
            Use "MS" for calendar months.
        temporal_size: Consecutive buckets per group (default 1). Set to 3 with
            `temporal_freq="MS"` for a three-month window.
        temporal_stride: Buckets between window starts. Defaults to 1.
        temporal_keep: Which observation to keep per raster in each bucket,
            "first" or "last" (default).
        temporal_missing: If any time series lacks an observation in a bucket,
            skip the window ("skip", default) or raise an error ("raise").
        chip_size: Side length of each square chip in pixels.
        chip_overlap: Shared pixels per axis (integer) or fraction of the
            side in [0, 1) (float), rounded down to whole pixels. Defaults
            to 0. With 256-pixel chips, 0.25 shares 64 pixels and advances
            192 pixels per step.
        chip_padding: Mirror pixels ("reflect", default), repeat the edge
            ("edge"), copy from the opposite side ("wrap") or fill with a
            fixed value ("constant") beyond the raster boundary.
        chip_constant_value: Fill for `chip_padding="constant"`. Defaults to 0.
        merge_window: Blend overlapping logits with a Hann window ("hann",
            default) to reduce seams from chip edges. Use "boxcar" for equal
            weights. Other tapers are "triang", "blackman", "hamming", "bartlett", "parzen",
            "bohman", "blackmanharris", "nuttall" and "barthann". The window
            only affects pixels covered by multiple chips.
        nodata: Value of pixels without a class, as the targets mark them; never a class value.
        color_map: Class ID to hex colour. Unlisted classes use the palette.
        mask: Optional names of prepared boolean rasters. Only masks present
            in the prepared inputs apply. A true pixel in any supplied mask
            invalidates all merged class scores there. Each supplied mask
            must have one spatial layer per prediction.
        thresholds: Minimum winning probability for all classes or by class ID.
            Unlisted classes use 0.5. Lower scores yield `nodata`. None keeps
            every valid winner. Logits and probabilities remain available.

    Raises:
        ValueError: Class IDs are invalid, a colour names an unknown class,
            or `thresholds` is outside [0, 1].

    Examples:
        >>> pipeline = SegmentationPipeline(
        ...     model, class_map={0: "water", 1: "trees"}, nodata=255,
        ...     chip_size=224, chip_overlap=0.25, preprocessing=preprocessing,
        ... )
        >>> output = pipeline(rasters=scene)
        >>> logits = output.logits
    """

    input_type = SegmentationInput
    output_type = SegmentationOutput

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
        chip_size: int,
        chip_overlap: int | float = 0,
        chip_padding: Padding = "reflect",
        chip_constant_value: int | float = 0,
        merge_window: MergeWindow = "hann",
        nodata: int,
        color_map: dict[int, str] | None = None,
        mask: str | Sequence[str] | None = None,
        thresholds: float | dict[int, float] | None = 0.5,
    ) -> None:
        if not class_map:
            raise ValueError("class_map must contain at least one class")
        if set(class_map) != set(range(len(class_map))):
            raise ValueError(
                "class_map keys must be consecutive class values starting at 0"
            )

        if nodata in class_map:
            raise ValueError(f"nodata {nodata} is a class value of class_map")

        for class_id in color_map or {}:
            if class_id not in class_map:
                raise ValueError(f"unknown class ID {class_id} in color_map")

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

        self.temporal_freq = temporal_freq
        self.temporal_size = temporal_size
        self.temporal_stride = temporal_stride
        self.temporal_keep: Literal["first", "last"] = temporal_keep
        self.temporal_missing: Literal["skip", "raise"] = temporal_missing
        self.chip_size = chip_size
        self.chip_overlap = chip_overlap
        self.chip_padding: Padding = chip_padding
        self.chip_constant_value = chip_constant_value
        self.merge_window: MergeWindow = merge_window

        self.class_map = class_map
        self.nodata = nodata
        self.color_map = color_map
        self.mask = mask
        self.thresholds = thresholds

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

    @property
    def thresholds(self) -> dict[int, float] | None:
        """Return the per-class cutoffs used for prediction and saved releases."""
        return self._thresholds

    @thresholds.setter
    def thresholds(self, value: float | dict[int, float] | None) -> None:
        if value is None:
            self._thresholds = None
            return

        if isinstance(value, dict):
            unknown = value.keys() - self.class_map.keys()
            if unknown:
                raise ValueError(f"unknown class IDs in thresholds: {unknown}")
            thresholds = {i: value.get(i, 0.5) for i in self.class_map}
        else:
            thresholds = dict.fromkeys(self.class_map, float(value))

        for class_id, cutoff in thresholds.items():
            if not 0 <= cutoff <= 1:
                raise ValueError(
                    f"threshold for class {class_id} must be between 0 and 1"
                )
        self._thresholds = thresholds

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
        raster_chip_size: int | None = None,
        staging_folder: URLPath | None = None,
    ) -> SegmentationOutput:
        """Predict a class for each pixel.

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
            raster_chip_size: Side length of the pieces read from a large raster,
                as described in `predict`.
            staging_folder: Directory for intermediate data.

        Returns:
            The validated segmentation output.
        """
        data = SegmentationInput(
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
            raster_chip_size=raster_chip_size,
            staging_folder=staging_folder,
        )

    def ingest(
        self, *, data: SegmentationInput, staging_folder: URLPath | None = None
    ) -> NamedRasters:
        """Return named observations before preprocessing.

        Args:
            data: Validated segmentation input. Supplied rasters skip acquisition.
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
        raster_chip_size: int | None = None,
        staging_folder: URLPath | None = None,
    ) -> SegmentationOutput:
        """Return the merged logits for each temporal group.

        Args:
            rasters: Prepared rasters keyed by model input name.
            device: Inference device or `"auto"` for automatic selection.
            dtype: Floating-point precision for inference.
            batch_size: Maximum number of model chips per call.
            raster_chip_size: Side length of the pieces in pixels, extended to
                hold whole model chips. Defaults to the Dask chunk size, or
                1024 for a raster in memory.
            staging_folder: Directory for the merged logits.
        """
        raster_keys = self.model.required_in_keys
        missing = [key for key in raster_keys if key not in rasters]
        if missing:
            raise KeyError(
                f"Missing model raster inputs {missing} after preprocessing. "
                f"Available rasters: {list(rasters)}."
            )

        mask_keys = [self.mask] if isinstance(self.mask, str) else self.mask or ()
        mask_keys = [key for key in mask_keys if key in rasters]

        temporal_inputs = {key: rasters[key] for key in [*raster_keys, *mask_keys]}
        groups = iter_temporal_windows(
            temporal_inputs,
            freq=self.temporal_freq,
            size=self.temporal_size,
            stride=self.temporal_stride,
            keep=self.temporal_keep,
            missing=self.temporal_missing,
        )

        inputs_by_group: list[NamedRasters] = []
        masks: list[xr.DataArray] = []
        for group in groups:
            group_rasters = {key: group[key] for key in raster_keys}
            inputs_by_group.append(group_rasters)
            if mask_keys:
                masks.append(
                    self._invalid_mask(
                        group, next(iter(group_rasters.values())), mask_keys
                    )
                )

        if not inputs_by_group:
            raise ValueError("no complete temporal group for segmentation")

        store = None
        if staging_folder is not None:
            store = create_upath(staging_folder) / "logits"

        merged_logits = predict_rasters(
            self.model,
            inputs_by_group,
            chip_size=self.chip_size,
            chip_overlap=self.chip_overlap,
            chip_padding=self.chip_padding,
            chip_constant_value=self.chip_constant_value,
            merge_window=self.merge_window,
            raster_chip_size=raster_chip_size,
            device=device,
            dtype=dtype,
            batch_size=batch_size,
            store=store,
        )

        for index, invalid in enumerate(masks):
            merged_logits[index] = merged_logits[index].where(~invalid)

        timespans = [group_timespan(group) for group in inputs_by_group]
        logits = concat_temporal_windows(merged_logits, timespans)
        return self.postprocess(logits)

    @staticmethod
    def _invalid_mask(
        group: NamedRasters, image: Raster, mask_keys: Sequence[str]
    ) -> xr.DataArray:
        """Combine prediction masks on one source grid before chipping."""
        layers = []
        for name in mask_keys:
            layer = group[name]
            if not isinstance(layer, xr.DataArray) or layer.dtype.kind != "b":
                raise TypeError(f"mask {name!r} must be a boolean DataArray")
            if (
                layer.dims != image.gs.spatial_dims
                or layer.gs.geobox != image.gs.geobox
            ):
                raise ValueError(
                    f"mask {name!r} must be one spatial layer on the prediction grid"
                )
            xr.align(image, layer, join="exact", copy=False)
            layers.append(layer)

        invalid = layers[0]
        for layer in layers[1:]:
            invalid = invalid | layer
        return invalid

    def postprocess(self, logits: xr.DataArray) -> SegmentationOutput:
        """Attach the legend and confidence threshold to the merged logits."""
        return SegmentationOutput(
            logits=typed(logits.rename("logits")),
            class_map=self.class_map,
            nodata=self.nodata,
            color_map=self.color_map,
            thresholds=self.thresholds,
        )
