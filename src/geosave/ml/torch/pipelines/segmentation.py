"""Semantic segmentation and change detection on the source grid."""

from collections.abc import Sequence
from itertools import batched
from typing import Literal, Self

import torch
import xarray as xr
from pydantic import (
    Field,
    ValidatorFunctionWrapHandler,
    field_validator,
    model_validator,
)

from geosave.geodata.raster.sampling.chipper import RasterChipper
from geosave.geodata.raster.sampling.merger import MergeWindow, RasterMerger
from geosave.geodata.raster.sampling.temporal import (
    group_timespan,
    iter_temporal,
    stack_temporal,
)
from geosave.geodata.raster.transform.extent import Padding
from geosave.geodata.raster.utils.tensor import resolve_torch_dtype
from geosave.geodata.region.region import GeoRegion
from geosave.geodata.utils.datetime import Freq
from geosave.geodata.utils.storage import create_upath
from geosave.ml.pipeline.base import BasePipeline
from geosave.ml.pipeline.ingestion.raster.base import RasterIngestor
from geosave.ml.pipeline.prediction.segmentation import (
    SegmentationOutput,
    _resolve_thresholds,
)
from geosave.ml.pipeline.preprocessing.raster.base import RasterPreprocessor
from geosave.ml.pipeline.typing import PipelineInput
from geosave.ml.pipeline.utils import dispatch
from geosave.ml.torch.models.composition.model import Model
from geosave.ml.torch.pipelines.utils import collate_inputs, resolve_device
from geosave.typing import NamedRasters, Raster, URLPath


class SegmentationInput(PipelineInput):
    """Provide exactly one of region or rasters for segmentation."""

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


class SegmentationPipeline(BasePipeline[SegmentationInput, SegmentationOutput]):
    """Predict semantic segmentation logits on the source grid.

    Each temporal group produces one band per class. The output derives
    class IDs, confidence and probabilities from the merged logits on demand.

    Args:
        model: Trained model operating on prepared inputs.
        preprocessor: Ordered preparation of named rasters.
        ingestor: Products available for regional predictions.
        class_map: Class value to name, one per logit band: logit band `i`
            is class value `i`.
        temporal_freq: Calendar bucket frequency, daily ("D") by default.
            Use "MS" for calendar months.
        temporal_size: Consecutive buckets per group (default 1). Set to 3 with
            `temporal_freq="MS"` for a three-month window.
        temporal_stride: Buckets between window starts. Defaults to 1.
        temporal_keep: Which observation to keep per raster in each bucket,
            "first" or "last" (default).
        temporal_missing: Skip windows missing any dated input in any
            bucket ("skip", default) or raise an error ("raise").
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
        ...     chip_size=224, chip_overlap=0.25, preprocessor=preprocessor,
        ... )
        >>> output = pipeline(rasters=scene)
        >>> logits = output.logits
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

        self.model = model
        self.ingestor = ingestor
        self.preprocessor = (
            preprocessor if preprocessor is not None else RasterPreprocessor()
        )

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

    @property
    def thresholds(self) -> dict[int, float] | None:
        """Return the per-class cutoffs used for prediction and saved releases."""
        return self._thresholds

    @thresholds.setter
    def thresholds(self, value: float | dict[int, float] | None) -> None:
        self._thresholds = _resolve_thresholds(value, self.class_map)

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
        self, data: SegmentationInput, *, staging_folder: URLPath | None = None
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
        data: SegmentationInput,
        *,
        device: str = "auto",
        dtype: str = "float32",
        batch_size: int = 8,
        staging_folder: URLPath | None = None,
    ) -> SegmentationOutput:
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
    ) -> SegmentationOutput:
        """Return the merged logits for each temporal group."""
        context_readers = self.model.context
        pixel_keys = self.model.pixel_keys
        mask_keys = [self.mask] if isinstance(self.mask, str) else self.mask or ()
        mask_keys = [key for key in mask_keys if key in rasters]

        temporal_inputs = {key: rasters[key] for key in [*pixel_keys, *mask_keys]}
        groups = iter_temporal(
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
            pixels = {key: group[key] for key in pixel_keys}
            inputs_by_group.append(pixels)
            if mask_keys:
                masks.append(
                    self._invalid_pixels(group, next(iter(pixels.values())), mask_keys)
                )

        chipper = RasterChipper(
            inputs_by_group,
            size=self.chip_size,
            overlap=self.chip_overlap,
            mode=self.chip_padding,
            constant_value=self.chip_constant_value,
        )

        store = None
        if staging_folder is not None:
            store = create_upath(staging_folder) / "logits"
        merger = RasterMerger(chipper, window=self.merge_window, store=store)

        target_device = resolve_device(device)
        precision = resolve_torch_dtype(dtype)
        self.model.to(target_device).eval()

        merged_logits = []
        for batch in batched(chipper.iter_loaded(), batch_size):
            indices, chips = zip(*batch, strict=True)
            inputs = collate_inputs(chips, context_readers, target_device)

            with torch.autocast(
                target_device.type, dtype=precision, enabled=precision != torch.float32
            ):
                batch_logits = self.model(**inputs)

            values = batch_logits.float().cpu().numpy()
            merged_logits.extend(merger.merge_batch(indices, values))

        for index, invalid in enumerate(masks):
            merged_logits[index] = merged_logits[index].where(~invalid)

        timespans = [group_timespan(group) for group in inputs_by_group]
        logits = stack_temporal(merged_logits, timespans)
        return self.postprocess(logits)

    @staticmethod
    def _invalid_pixels(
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
            logits=logits.rename("logits"),
            class_map=self.class_map,
            nodata=self.nodata,
            color_map=self.color_map,
            thresholds=self.thresholds,
        )
