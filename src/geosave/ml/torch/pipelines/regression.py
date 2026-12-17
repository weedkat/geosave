"""Estimate continuous quantities on the source grid."""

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
from geosave.ml.pipeline.prediction.regression import RegressionOutput
from geosave.ml.pipeline.preprocessing.raster.base import RasterPreprocessor
from geosave.ml.pipeline.typing import PipelineInput
from geosave.ml.pipeline.utils import dispatch
from geosave.ml.torch.models.composition.model import Model
from geosave.ml.torch.pipelines.utils import collate_inputs, resolve_device
from geosave.typing import NamedRasters, Raster, URLPath


class RegressionInput(PipelineInput):
    """Provide exactly one of region or rasters for regression."""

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


class RegressionPipeline(BasePipeline[RegressionInput, RegressionOutput]):
    """Predict quantities per pixel.

    ```text
    input      rasters: named model arrays
    estimates  (band, y, x) per temporal group, merged on the source grid
    output     estimates: one float32 variable per band ((time,) y, x) at the root
    ```

    Args:
        model: Trained model operating on prepared inputs.
        preprocessor: Ordered preparation of named rasters.
        ingestor: Products available for regional predictions.
        variables: One name per model output channel, in order. Granite biomass
            predicts only `["biomass"]`. A model trained with two output channels
            could predict `["biomass", "height"]`. These names become variables
            in `output.estimates`. They do not change the model's channel count.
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
        merge_window: Blend overlapping estimates with a Hann window ("hann",
            default) to reduce seams from chip edges. Use "boxcar" for equal
            weights. Other tapers are "triang", "blackman", "hamming", "bartlett", "parzen",
            "bohman", "blackmanharris", "nuttall" and "barthann". The window
            only affects pixels covered by multiple chips.
        units: One unit per variable, in band order. Repeat a shared unit
            for each variable. None leaves units unspecified.

    Raises:
        TypeError: `units` is a single string.
        ValueError: Variable names are missing or repeated, or the number
            of units differs from the number of variables.

    Examples:
        >>> pipeline = RegressionPipeline(model, variables=["biomass"], chip_size=224)
    """

    def __init__(
        self,
        model: Model,
        *,
        variables: list[str],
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
        units: list[str] | None = None,
    ) -> None:
        if not variables or len(set(variables)) != len(variables):
            raise ValueError("regression needs one distinct name per variable")
        if isinstance(units, str):
            raise TypeError("units must be a list with one entry per variable")
        if units is not None and len(units) != len(variables):
            raise ValueError("units must have one entry per variable")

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

        self.variables = variables
        self.units = units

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
        self, data: RegressionInput, *, staging_folder: URLPath | None = None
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
        data: RegressionInput,
        *,
        device: str = "auto",
        dtype: str = "float32",
        batch_size: int = 8,
        staging_folder: URLPath | None = None,
    ) -> RegressionOutput:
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
    ) -> RegressionOutput:
        """Merge chip estimates on each source grid and interpret the result."""
        context_readers = self.model.context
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
        chipper = RasterChipper(
            groups,
            size=self.chip_size,
            overlap=self.chip_overlap,
            mode=self.chip_padding,
            constant_value=self.chip_constant_value,
        )

        store = None
        if staging_folder is not None:
            store = create_upath(staging_folder) / "estimates"
        merger = RasterMerger(chipper, window=self.merge_window, store=store)

        target_device = resolve_device(device)
        precision = resolve_torch_dtype(dtype)
        self.model.to(target_device).eval()

        merged_estimates = []
        for batch in batched(chipper.iter_loaded(), batch_size):
            indices, chips = zip(*batch, strict=True)
            inputs = collate_inputs(chips, context_readers, target_device)

            with torch.autocast(
                target_device.type, dtype=precision, enabled=precision != torch.float32
            ):
                batch_estimates = self.model(**inputs)

            values = batch_estimates.float().cpu().numpy()
            merged_estimates.extend(merger.merge_batch(indices, values))

        timespans = [group_timespan(group) for group in groups]
        estimates = stack_temporal(merged_estimates, timespans)
        return self.postprocess(estimates)

    def postprocess(self, estimates: xr.DataArray) -> RegressionOutput:
        """Name each band of the merged estimates and attach its unit.

        Raises:
            ValueError: The number of bands differs from the number of variables.
        """
        if estimates.sizes["band"] != len(self.variables):
            raise ValueError(
                f"the model returns {estimates.sizes['band']} bands, "
                f"but the pipeline names {len(self.variables)} variables"
            )

        quantities = estimates.assign_coords(band=self.variables).to_dataset("band")

        if self.units is not None:
            for name, unit in zip(self.variables, self.units, strict=True):
                quantities[name] = quantities[name].assign_attrs(units=unit)

        return RegressionOutput(estimates=quantities)
