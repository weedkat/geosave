"""Acquire stored measurements from a STAC collection."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, TypedDict

import odc.stac
import pystac
from odc.geo import CRS
from odc.geo.geobox import GeoBox

from geosave.geodata.region.region import GeoRegion
from geosave.geodata.stac.load import StacLoadOptions, load_dataset, load_native
from geosave.geodata.stac.search.api import StacClient
from geosave.geodata.stac.search.query import StacQuery
from geosave.geodata.stac.search.table import StacTable
from geosave.typing import Dataset, DataTree


class Provider(TypedDict):
    """Fields used by the loader. Products can declare additional catalog keys."""

    open_client: Callable[[], StacClient | StacTable]
    collection: str
    stac_cfg: odc.stac.ConversionConfig


@dataclass(kw_only=True)
class StacProduct(ABC):
    """Acquire a product on a shared grid or at native resolutions.

    Select a catalog in `provider_config`. Override `build_query` for search
    criteria, `filter_items` for local selection and `build_load_options` for
    ODC settings shared by both grids.

    Args:
        bands: Ordered measurement names.
        resolution: Pixel size in destination CRS units. None lets ODC infer it.
        crs: Destination CRS. With a resolution, defaults to the region's UTM zone.
        resampling: Update the product defaults for both loaders. A string
            updates "*". A mapping updates only the named entries. None
            keeps all defaults.
        chunks: Dask chunk sizes. None uses one date and 1024 pixels per side.
        filter: CQL2 text, e.g. `eo:cloud_cover <= 20`.
        sortby: Search fields, e.g. `["-properties.datetime"]`.
        max_items: Cap on search results.
        limit: Server page size hint.
        groupby: ODC grouping. Defaults to "solar_day". Use "id" for one step per Item.
        with_properties: Item properties to load as data variables along time.
    """

    name: ClassVar[str]
    available_bands: ClassVar[tuple[str, ...] | None] = None
    default_resampling: ClassVar[Mapping[str, str]] = {}

    bands: list[str]
    resolution: float | None = None
    crs: str | None = None
    resampling: str | dict[str, str] | None = None
    chunks: dict[str, int] | None = None

    filter: str | None = None
    sortby: list[str] | None = None
    max_items: int | None = None
    limit: int | None = None

    groupby: str = "solar_day"
    with_properties: Sequence[str | Mapping[str, Any]] | None = None

    def __post_init__(self) -> None:
        if not self.bands or len(set(self.bands)) != len(self.bands):
            raise ValueError("bands must contain one or more unique names")
        if self.available_bands is not None:
            for band in self.bands:
                if band not in self.available_bands:
                    raise ValueError(f"{band!r} is not a {self.name} band")

    @property
    @abstractmethod
    def provider_config(self) -> Provider:
        """The selected provider's collection and loading rules."""

    @property
    def collection(self) -> str:
        """Collection ID at the selected provider."""
        return self.provider_config["collection"]

    @property
    def client(self) -> StacClient | StacTable:
        """Client used for searches and asset signing."""
        return self.provider_config["open_client"]()

    def build_query(self, region: GeoRegion) -> StacQuery:
        """Build the regional search query without contacting the catalog."""
        query = StacQuery(
            collections=[self.collection],
            max_items=self.max_items,
            limit=self.limit,
        ).set_region(region)

        if self.filter is not None:
            query = query.and_filter(self.filter)

        if self.sortby is not None:
            query = query.sort_by(*self.sortby)

        return query

    def filter_items(self, items: list[pystac.Item]) -> list[pystac.Item]:
        """Filter catalog results before returning them from `search`.

        By default, keep all results. Explicit Items passed to `load` or
        `load_tree` bypass this step.
        """
        return items

    def search(self, region: GeoRegion) -> list[pystac.Item]:
        """Find Items covering the region and its timespan without reading raster values."""
        query = self.build_query(region)
        items = self.client.search_items(query)
        return self.filter_items(items)

    def build_load_options(self, items: Sequence[pystac.Item]) -> StacLoadOptions:
        """Build fresh ODC options shared by `load` and `load_tree`.

        Args:
            items: Selected Items, available to products with variable calibration.

        Returns:
            ODC options for these observations. Each loader adds its grid settings.
        """
        methods = dict(self.default_resampling)
        if isinstance(self.resampling, str):
            methods["*"] = self.resampling
        elif self.resampling is not None:
            methods.update(self.resampling)

        chunks = self.chunks
        if chunks is None:
            chunks = {"time": 1, "y": 1024, "x": 1024}

        return {
            "bands": self.bands,
            "groupby": self.groupby,
            "resampling": methods,
            "stac_cfg": self.provider_config["stac_cfg"],
            "patch_url": self.client.patch_url,
            "chunks": {**chunks},
            "with_properties": self.with_properties,
        }

    def load(
        self,
        region: GeoRegion,
        *,
        geobox: GeoBox | None = None,
        items: list[pystac.Item] | None = None,
    ) -> Dataset:
        """Load selected Items onto one grid without decoding stored values.

        Args:
            region: Search extent and dates. Its extent also sets the default grid.
            geobox: Exact output grid, e.g. `labels.gs.geobox`.
            items: Explicit selection from this collection. Skips all search filters.

        Returns:
            A lazy Dataset. Fused bands can come from different Items.
        """
        if items is None:
            items = self.search(region)

        if not items:
            raise ValueError(f"no {self.name} acquisition to load")

        options = self.build_load_options(items)

        if geobox is not None:
            options["geobox"] = geobox
        else:
            options.update(
                geopolygon=region.extent, resolution=self.resolution, crs=self.crs
            )
            if self.crs is None and self.resolution is not None:
                options["crs"] = CRS.utm(region.extent.centroid)

        return load_dataset(items, **options)

    def load_tree(
        self,
        region: GeoRegion,
        *,
        items: list[pystac.Item] | None = None,
    ) -> DataTree:
        """Load a regional mosaic at each native resolution.

        Args:
            region: Area to crop and dates to search.
            items: Items from this collection. Supply them to skip the search.

        Returns:
            Lazy DataTree with one leaf per source CRS and resolution, finest first.
            The first Item defines the band layout for all observations.

        Examples:
            >>> tree = product.load_tree(region)
            >>> reflectance = tree["grid_0"].to_dataset()
        """
        if items is None:
            items = self.search(region)

        if not items:
            raise ValueError(f"no {self.name} acquisition to load")

        options = self.build_load_options(items)
        options["geopolygon"] = region.extent
        return load_native(items, **options)
