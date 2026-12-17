"""Acquire stored measurements from a STAC collection."""

from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any, ClassVar

import pystac
from odc.geo import CRS
from odc.geo.geobox import GeoBox
from odc.stac import ConversionConfig

from geosave.geodata.products.stac.load import (
    StacLoadOptions,
    load_dataset,
    load_native,
)
from geosave.geodata.products.stac.stamps import Stamp
from geosave.geodata.region.region import GeoRegion
from geosave.geodata.stac.search.api import StacClient
from geosave.geodata.stac.search.query import StacQuery
from geosave.typing import Dataset, DataTree

from ..base import RasterProduct


@dataclass(frozen=True, kw_only=True)
class StacProvider:
    """How a provider publishes one product in its catalog.

    Args:
        open_client: Construct the STAC client with the provider's signing policy.
        collection: Collection ID to search.
        stac_cfg: ODC asset declarations and aliases used for loading and stamping.
    """

    open_client: Callable[[], StacClient]
    collection: str
    stac_cfg: ConversionConfig | None = None


@dataclass(kw_only=True)
class StacProduct(RasterProduct):
    """Acquire a product on a shared grid or at native resolutions.

    Implement the `provider_config` property to return the collection's
    StacProvider. Override `build_query` to constrain the catalog search,
    `filter_items` to filter the returned Items and `build_load_options`
    to customize both loaders. Use `stamps` to choose metadata for each grid.
    Set `default_resampling` by band, using "*" for the fallback.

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
        with_properties: Item properties to attach as time coordinates.
    """

    default_resampling: ClassVar[Mapping[str, str]] = {}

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

    @property
    @abstractmethod
    def provider_config(self) -> StacProvider:
        """The selected provider's collection and loading rules."""

    @property
    def collection(self) -> str:
        """Collection ID at the selected provider."""
        return self.provider_config.collection

    @cached_property
    def client(self) -> StacClient:
        """Client used for searches and asset signing."""
        return self.provider_config.open_client()

    @property
    def grid_resampling(self) -> dict[str, str]:
        """Resolve product defaults and caller overrides for both loaders."""
        methods = dict(self.default_resampling)
        if isinstance(self.resampling, str):
            methods["*"] = self.resampling
        elif self.resampling is not None:
            methods.update(self.resampling)

        return methods

    @property
    def stamps(self) -> tuple[str | Stamp, ...]:
        """Metadata operations the STAC loader applies after stamping nodata."""
        return ("raster", "eo", "properties")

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
        """Find Items covering the region and its timespan without reading pixels."""
        query = self.build_query(region)
        items = self.client.search_items(query)
        return self.filter_items(items)

    def build_load_options(self) -> StacLoadOptions:
        """Build fresh ODC options shared by `load` and `load_tree`.

        Each loader adds its grid settings to the returned mapping.
        """
        chunks = self.chunks
        if chunks is None:
            chunks = {"time": 1, "y": 1024, "x": 1024}

        return StacLoadOptions(
            bands=self.bands,
            groupby=self.groupby,
            resampling=self.grid_resampling,
            stac_cfg=self.provider_config.stac_cfg,
            patch_url=self.client.patch_url,
            chunks={**chunks},
            with_properties=self.with_properties,
        )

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

        options = self.build_load_options()

        if geobox is not None:
            options["geobox"] = geobox
        else:
            options.update(
                geopolygon=region.extent, resolution=self.resolution, crs=self.crs
            )
            if self.crs is None and self.resolution is not None:
                options["crs"] = CRS.utm(region.extent.centroid)

        return load_dataset(items, stamps=self.stamps, **options)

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

        options = self.build_load_options()
        options["geopolygon"] = region.extent
        return load_native(items, stamps=self.stamps, **options)
