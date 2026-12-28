"""Estimate continuous quantities on the source grid."""

from collections.abc import Sequence
from typing import Literal, Self
from uuid import uuid4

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

from geosave.geodata.conventions import DEFAULT_ITEM_ID_FORMAT
from geosave.geodata.io.storage import create_upath, refuse_existing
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
    Freq,
    MergeWindow,
    NamedRasters,
    Padding,
    Raster,
    URLPath,
)
from geosave.utils.timespan import SomeTimespan, Timespan


class RegressionInput(PipelineInput):
    """Supply rasters, a region, a bounding box or a place for regression."""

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


class RegressionOutput(PipelineOutput):
    """Estimated variables on the prediction grid."""

    estimates: xr.Dataset

    def to_stac_catalog(
        self,
        destination: URLPath,
        *,
        format_id: str = DEFAULT_ITEM_ID_FORMAT,
        overwrite: bool = False,
    ) -> gpd.GeoDataFrame:
        """Write one COG per variable and observation and return the STAC catalog.

        Each run writes to a fresh asset directory and saves the catalog last.
        An interrupted run can leave unreferenced files in that directory.

        Args:
            destination: Folder for assets and `catalog.parquet`.
            format_id: Unique Item ID template. Defaults to the MGRS square,
                footprint centroid longitude and latitude, and UTC start time.
            overwrite: Replace an existing catalog while retaining its assets.

        Returns:
            The saved STAC catalog with one Item per temporal group.
        """
        from geosave.geodata.stac.assets.geotiff import write_dataset_cogs
        from geosave.geodata.stac.item import StacItem
        from geosave.geodata.vector.catalog import create_catalog

        root = create_upath(destination)
        path = root / "catalog.parquet"
        refuse_existing(path, overwrite=overwrite)

        estimates = self.estimates
        if not estimates.gs.spatial_vars or not estimates.sizes.get("time", 1):
            raise ValueError("A catalog needs at least one estimate and observation")
        scenes = [estimates]
        if "time" in estimates.dims:
            scenes = [estimates.isel(time=i) for i in range(estimates.sizes["time"])]

        # Resolve all IDs before writing so two scenes cannot share a folder.
        items = [StacItem.from_ds(scene, format_id=format_id) for scene in scenes]
        if len({item.id for item in items}) != len(items):
            raise ValueError("Repeated Item id. Choose a more specific format_id.")

        assets = root / "assets" / uuid4().hex
        for item, scene in zip(items, scenes, strict=True):
            write_dataset_cogs(item, scene, assets)

        catalog = create_catalog(items)
        catalog.stac.to_geoparquet(path, overwrite=overwrite)
        return catalog


class RegressionPipeline(TorchPipeline[RegressionInput, RegressionOutput]):
    """Predict quantities per pixel.

    ```text
    input      rasters: named model arrays
    estimates  (band, y, x) per temporal group, merged on the source grid
    output     estimates: one float32 variable per band ((time,) y, x) at the root
    ```

    Args:
        model: Trained model operating on prepared inputs.
        preprocessing: Ordered preparation of named rasters.
        source_keys: Required raster names before preprocessing. Training supplies
            its raster columns. Otherwise the configured product names apply.
        products: Products keyed by source name for regional prediction.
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

    input_type = RegressionInput
    output_type = RegressionOutput

    def __init__(
        self,
        model: Module,
        *,
        variables: list[str],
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
        units: list[str] | None = None,
    ) -> None:
        if not variables or len(set(variables)) != len(variables):
            raise ValueError("regression needs one distinct name per variable")
        if isinstance(units, str):
            raise TypeError("units must be a list with one entry per variable")
        if units is not None and len(units) != len(variables):
            raise ValueError("units must have one entry per variable")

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

        self.variables = variables
        self.units = units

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
        raster_chip_size: int | None = None,
        staging_folder: URLPath | None = None,
    ) -> RegressionOutput:
        """Estimate continuous values for each pixel.

        Supply exactly one of `rasters`, `region`, `bbox` or `place`.

        Args:
            rasters: Named observations or a single raster for one known source.
            region: Area and dates for product acquisition.
            bbox: WGS84 (west, south, east, north) or a box with a CRS.
            place: Place name that resolves to a single boundary.
            timespan: Acquisition dates for `bbox` or `place`.
            device: Inference device or `"auto"` for automatic selection.
            dtype: Floating-point precision for inference.
            batch_size: Maximum number of model chips per call.
            raster_chip_size: Side length in pixels of the pieces a large raster
                is read in, extended to hold whole model chips. Defaults to the
                Dask chunk size, or 1024 for a raster in memory.
            staging_folder: Directory for intermediate data.

        Returns:
            The validated regression output.
        """
        data = RegressionInput(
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
        self, *, data: RegressionInput, staging_folder: URLPath | None = None
    ) -> NamedRasters:
        """Return named observations before preprocessing.

        Args:
            data: Validated regression input. Supplied rasters skip acquisition.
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
    ) -> RegressionOutput:
        """Return the merged estimates for each temporal group.

        Args:
            rasters: Prepared rasters keyed by model input name.
            device: Inference device or `"auto"` for automatic selection.
            dtype: Floating-point precision for inference.
            batch_size: Maximum number of model chips per call.
            raster_chip_size: Side length in pixels of the pieces a large raster
                is read in, extended to hold whole model chips. Defaults to the
                Dask chunk size, or 1024 for a raster in memory.
            staging_folder: Directory for the merged estimates.
        """
        raster_keys = self.model.required_in_keys
        missing = [key for key in raster_keys if key not in rasters]
        if missing:
            raise KeyError(
                f"Missing model raster inputs {missing} after preprocessing. "
                f"Available rasters: {list(rasters)}."
            )

        rasters = {key: rasters[key] for key in raster_keys}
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
            raise ValueError("no complete temporal group for regression")

        store = None
        if staging_folder is not None:
            store = create_upath(staging_folder) / "estimates"

        merged_estimates = predict_rasters(
            self.model,
            groups,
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

        timespans = [group_timespan(group) for group in groups]
        return self.postprocess(concat_temporal_windows(merged_estimates, timespans))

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
