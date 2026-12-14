"""Load Sentinel-2 L2A reflectance and scene classification from STAC."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import pystac
import xarray as xr
from odc.stac import ConversionConfig

from geosave.geodata.products.stac.stamps import Stamp
from geosave.geodata.products.stac.stamps.raster import (
    read_band_attrs,
    stamp_raster_band,
)
from geosave.geodata.products.stac.stamps.sources import resolve_sources
from geosave.geodata.region.region import GeoRegion
from geosave.geodata.stac.search.api import StacClient
from geosave.geodata.stac.search.query import StacQuery

from ..base import StacProduct, StacProvider

REFLECTANCE_BANDS = (
    "B01", "B02", "B03", "B04", "B05", "B06",
    "B07", "B08", "B8A", "B09", "B11", "B12",
)  # fmt: skip

# Scene classification IDs from https://sentiwiki.copernicus.eu/web/s2-processing
SCL_CLASS_MAP = {
    0: "no_data",
    1: "saturated_or_defective",
    2: "dark_area_pixels",
    3: "cloud_shadows",
    4: "vegetation",
    5: "not_vegetated",
    6: "water",
    7: "unclassified",
    8: "cloud_medium_probability",
    9: "cloud_high_probability",
    10: "thin_cirrus",
    11: "snow",
}

# https://custom-scripts.sentinel-hub.com/custom-scripts/sentinel-2/scene-classification/
SCL_COLOR_MAP = {
    0: "#000000",
    1: "#FF0000",
    2: "#2F2F2F",
    3: "#643200",
    4: "#00A000",
    5: "#FFE65A",
    6: "#0000FF",
    7: "#808080",
    8: "#C0C0C0",
    9: "#FFFFFF",
    10: "#64C8FF",
    11: "#FF96FF",
}


class Provider(Enum):
    """STAC catalogs serving Sentinel-2 L2A."""

    planetary_computer = "planetary_computer"
    element84 = "element84"
    cdse = "cdse"


@dataclass(frozen=True, kw_only=True)
class L2AProvider(StacProvider):
    """How one catalog identifies tiles, processing versions and reflectance."""

    tile_key: str = "grid:code"
    baseline_key: str = "s2:processing_baseline"
    generation_key: str = "s2:generation_time"
    applied_offset_key: str | None = None


# Defaults for assets whose STAC metadata omits the storage type or fill.
ASSETS = {"*": {"data_type": "uint16", "nodata": 0}}

PROVIDERS = {
    Provider.planetary_computer: L2AProvider(
        open_client=StacClient.planetary_computer,
        collection="sentinel-2-l2a",
        stac_cfg={"assets": ASSETS},
        tile_key="s2:mgrs_tile",
    ),
    Provider.element84: L2AProvider(
        open_client=StacClient.element84,
        collection="sentinel-2-c1-l2a",
        stac_cfg={
            "assets": ASSETS,
            "aliases": {
                "B01": "coastal", "B02": "blue", "B03": "green", "B04": "red",
                "B05": "rededge1", "B06": "rededge2", "B07": "rededge3", "B08": "nir",
                "B8A": "nir08", "B09": "nir09", "B11": "swir16", "B12": "swir22",
                "SCL": "scl",
            },
        },
        applied_offset_key="earthsearch:boa_offset_applied",
    ),
    Provider.cdse: L2AProvider(
        open_client=StacClient.cdse,
        collection="sentinel-2-l2a",
        stac_cfg={
            "assets": ASSETS,
            "aliases": {
                "B01": "B01_60m", "B02": "B02_10m", "B03": "B03_10m", "B04": "B04_10m",
                "B05": "B05_20m", "B06": "B06_20m", "B07": "B07_20m", "B08": "B08_10m",
                "B8A": "B8A_20m", "B09": "B09_60m", "B11": "B11_20m", "B12": "B12_20m",
                "SCL": "SCL_20m",
            },
        },
        baseline_key="processing:version",
        generation_key="processing:datetime",
    ),
}  # fmt: skip


@dataclass(kw_only=True)
class Sentinel2L2A(StacProduct):
    """Surface reflectance and scene classification from Sentinel-2 L2A.

    Both loaders use the same version selection as `search`. Pass `items`
    to load an explicit selection. Each grid carries its bands' reflectance
    packing or SCL legend.

    Args:
        bands: Ordered reflectance bands and optional SCL.
        provider: Catalog providing these measurements.
        version: "latest" keeps the highest processing baseline for each
            satellite, tile and sensing time among the search results.
            A value like "05.09" selects that baseline. None keeps all versions.
        resolution: Pixel size in destination CRS units.
        crs: Destination CRS. None uses the region's UTM zone.
        resampling: Override the defaults of bilinear for reflectance and nearest for SCL.
        chunks: Dask chunks. Defaults to one date and 1024 pixels per side.
        filter: CQL2 text to narrow a search.
        sortby: STAC sort fields with optional signs.
        max_items: Maximum number of search results.
        limit: Server page size hint.
        groupby: ODC grouping. Defaults to "solar_day". Use "id" to keep Items separate.
        with_properties: Item properties to keep as time coordinates.
    """

    name = "Sentinel-2 L2A"
    description = "Surface reflectance and scene classification"
    available_bands = (*REFLECTANCE_BANDS, "SCL")
    default_resampling = {"*": "bilinear", "SCL": "nearest"}

    provider: Provider = Provider.planetary_computer
    version: str | None = "latest"
    resolution: float | None = 10.0

    @property
    def provider_config(self) -> L2AProvider:
        """The selected provider's asset and metadata declarations."""
        return PROVIDERS[self.provider]

    def build_query(self, region: GeoRegion) -> StacQuery:
        """Restrict the regional search to the requested processing baseline."""
        query = super().build_query(region)
        if self.version in (None, "latest"):
            return query

        baseline_field = {"property": self.provider_config.baseline_key}
        return query.and_filter({"op": "=", "args": [baseline_field, self.version]})

    def filter_items(self, items: list[pystac.Item]) -> list[pystac.Item]:
        """Keep the latest processing per acquisition when version is "latest"."""
        if self.version == "latest":
            return latest_per_acquisition(items, self.provider_config)

        return items

    @property
    def stamps(self) -> tuple[str | Stamp, ...]:
        """Keep EO metadata, requested properties, reflectance packing and SCL flags."""
        return ("eo", "properties", self.stamp_packing, stamp_scl)

    def stamp_packing(
        self,
        scene: xr.Dataset,
        items: Sequence[pystac.Item],
        stac_cfg: ConversionConfig | None,
    ) -> xr.Dataset:
        """Supply missing reflectance packing before comparing contributing Items."""
        stamped = {}
        for name, sources in resolve_sources(scene, items, stac_cfg).items():
            if name not in REFLECTANCE_BANDS:
                continue

            declarations = read_band_attrs(sources)
            for item, fields in declarations.items():
                fields.setdefault("scale_factor", 1e-4)
                fields["add_offset"] = reflectance_offset(
                    item, name, fields.get("add_offset"), self.provider_config
                )

            stamped[name] = stamp_raster_band(scene[name], declarations)

        return scene.assign(stamped)


def latest_per_acquisition(
    items: list[pystac.Item], provider: L2AProvider
) -> list[pystac.Item]:
    """Prefer the highest baseline, then the most recent generation on a tie."""
    latest = {}
    for item in items:
        props = item.properties
        tile = props.get(provider.tile_key)
        acquisition = (props.get("platform"), tile, item.datetime)
        baseline = props.get(provider.baseline_key) or ""

        # Keep an Item on its own when the catalog cannot identify its version.
        key = item.id if None in acquisition or not baseline else acquisition

        # The catalogs use zero-padded NN.NN baselines and UTC generation times.
        rank = (baseline, props.get(provider.generation_key) or "")
        if key not in latest or rank > latest[key][0]:
            latest[key] = (rank, item)

    return [item for _, item in latest.values()]


def reflectance_offset(
    item: pystac.Item, band: str, declared: float | None, provider: L2AProvider
) -> float:
    """Use the declared offset or the baseline unless Earth Search already applied it."""
    if (
        provider.applied_offset_key is not None
        and item.properties.get(provider.applied_offset_key) is True
    ):
        return 0.0
    if declared is not None:
        return declared

    baseline = item.properties.get(provider.baseline_key)
    if baseline is None:
        raise ValueError(
            f"Item {item.id!r} lacks an offset for {band} and the processing "
            f"baseline {provider.baseline_key!r}"
        )

    # https://sentiwiki.copernicus.eu/web/s2-processing
    return -0.1 if float(baseline) >= 4 else 0.0


def stamp_scl(
    scene: xr.Dataset,
    items: Sequence[pystac.Item],
    stac_cfg: ConversionConfig | None,
) -> xr.Dataset:
    """Attach the scene classification legend on grids containing SCL."""
    if "SCL" not in scene.data_vars:
        return scene

    return scene.gs.write_flags(SCL_CLASS_MAP, SCL_COLOR_MAP, target=["SCL"])
