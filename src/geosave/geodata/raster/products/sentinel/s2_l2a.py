"""Load Sentinel-2 L2A reflectance and scene classification from STAC."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, NotRequired

import numpy as np
import odc.stac
import orjson
import pystac

from geosave.geodata.region.region import GeoRegion
from geosave.geodata.stac.extensions import raster
from geosave.geodata.stac.load import StacLoadOptions
from geosave.geodata.stac.search.api import StacClient
from geosave.geodata.stac.search.query import StacQuery

from ..stac import Provider, StacProduct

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


class Sentinel2Provider(Provider):
    """Catalog settings and Item properties for one Sentinel-2 L2A provider."""

    tile_key: str
    baseline_key: str
    generation_key: str
    applied_offset_key: NotRequired[str]


# Defaults for assets whose STAC metadata omits the storage type or fill.
ASSETS = {"*": {"data_type": "uint16", "nodata": 0}}

PROVIDERS: dict[str, Sentinel2Provider] = {
    "planetary_computer": Sentinel2Provider(
        open_client=StacClient.planetary_computer,
        collection="sentinel-2-l2a",
        stac_cfg={"assets": ASSETS},
        tile_key="s2:mgrs_tile",
        baseline_key="s2:processing_baseline",
        generation_key="s2:generation_time",
    ),
    "element84": Sentinel2Provider(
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
        tile_key="grid:code",
        baseline_key="s2:processing_baseline",
        generation_key="s2:generation_time",
        applied_offset_key="earthsearch:boa_offset_applied",
    ),
    "cdse": Sentinel2Provider(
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
        tile_key="grid:code",
        baseline_key="processing:version",
        generation_key="processing:datetime",
    ),
}  # fmt: skip


@dataclass(kw_only=True)
class Sentinel2L2A(StacProduct):
    """Surface reflectance and scene classification from Sentinel-2 L2A.

    A processing baseline identifies how the imagery was processed. The same
    acquisition can appear under several baselines after reprocessing.

    Baselines observed in three sample Items per provider and acquisition date.
    Availability varies by tile and can change as providers update their archives.

    | Provider | 2021-07-20 | 2023-07-31 | 2025-07-31 |
    | --- | --- | --- | --- |
    | `planetary_computer` | `03.00` | `05.09`, `05.10` | `05.11` |
    | `element84` | `05.00` | `05.09` | `05.11` |
    | `cdse` | `05.00` | `05.10` | `05.11` |

    To inspect available baselines, search with `processing_baseline=None`
    and read `item.properties[product.provider_config["baseline_key"]]`.
    Both loaders use the same search unless you pass explicit `items`.

    For reflectance without a declared offset, GeoSave uses -0.1 from
    baseline 04.00 onward and 0 before it. When Earth Search reports that
    it already applied the offset, GeoSave uses 0.

    Args:
        bands: Ordered reflectance bands and optional SCL.
        provider: Catalog providing these measurements.
        processing_baseline: "latest" keeps the highest processing baseline for each
            satellite, tile and sensing time among the search results.
            The latest generation time breaks ties. Use "05.09" for an exact
            match or None to keep all baselines. Use `groupby="id"` to keep
            each Item separate when loading.
        resolution: Pixel size in destination CRS units.
        crs: Destination CRS. None uses the region's UTM zone.
        resampling: Override the defaults of bilinear for reflectance and nearest for SCL.
        chunks: Dask chunks. Defaults to one date and 1024 pixels per side.
        filter: CQL2 text to narrow a search.
        sortby: STAC sort fields with optional signs.
        max_items: Maximum number of search results.
        limit: Server page size hint.
        groupby: ODC grouping. Defaults to "solar_day". Use "id" to keep Items separate.
        with_properties: Item properties to load as data variables along time.
    """

    name = "Sentinel-2 L2A"
    available_bands = (*REFLECTANCE_BANDS, "SCL")
    default_resampling = {"*": "bilinear", "SCL": "nearest"}

    provider: Literal["planetary_computer", "element84", "cdse"] = "planetary_computer"
    processing_baseline: str | None = "latest"
    resolution: float | None = 10.0

    @property
    def provider_config(self) -> Sentinel2Provider:
        """The selected provider's asset and metadata declarations."""
        return PROVIDERS[self.provider]

    def build_query(self, region: GeoRegion) -> StacQuery:
        """Restrict the regional search to the requested processing baseline."""
        query = super().build_query(region)
        if self.processing_baseline in (None, "latest"):
            return query

        baseline_field = {"property": self.provider_config["baseline_key"]}
        return query.and_filter(
            {"op": "=", "args": [baseline_field, self.processing_baseline]}
        )

    def filter_items(self, items: list[pystac.Item]) -> list[pystac.Item]:
        """Keep the latest processing per acquisition when processing_baseline is "latest"."""
        if self.processing_baseline == "latest":
            return latest_per_acquisition(items, self.provider_config)

        return items

    def build_load_options(self, items: Sequence[pystac.Item]) -> StacLoadOptions:
        """Supply ODC with calibrated reflectance and the SCL legend for this selection."""
        options = super().build_load_options(items)
        cfg = self.provider_config["stac_cfg"]
        layout = odc.stac.extract_collection_metadata(items[0], cfg)
        assets = {}
        for name in self.bands:
            # Each Sentinel-2 measurement occupies its own asset. Keep the
            # provider's declared dtype and nodata, including byte-valued SCL.
            key = layout.canonical_name(name)
            band = layout[name]
            if not isinstance(band, odc.stac.RasterBandMetadata):
                raise ValueError(f"{name!r} is not a raster band")
            if name == "SCL":
                # ODC attaches these CF flags to the loaded band.
                hints = [color.removeprefix("#") for color in SCL_COLOR_MAP.values()]
                attrs = {
                    "flag_values": np.array(list(SCL_CLASS_MAP), dtype=band.data_type),
                    "flag_meanings": " ".join(SCL_CLASS_MAP.values()),
                    "color_hints": orjson.dumps(hints).decode(),
                }
            else:
                reflectance = (
                    self._reflectance_band(item, key)
                    for item in items
                    if key in item.assets
                )
                scale, offset, _ = raster.read_calibration(name, reflectance)
                attrs = {**band.attrs, "scale_factor": scale, "add_offset": offset}
            assets[key] = band.patch(attrs=attrs)

        options["stac_cfg"] = {**cfg, "assets": assets}
        return options

    def _reflectance_band(self, item: pystac.Item, key: str) -> raster.RasterBand:
        """Read an independent RasterBand with provider corrections applied."""
        band = raster.read_band(item.assets[key])
        if band.scale is None:
            band.scale = 1e-4

        provider = self.provider_config
        applied_key = provider.get("applied_offset_key")
        if applied_key and item.properties.get(applied_key) is True:
            band.offset = 0.0
        elif band.offset is None:
            baseline_key = provider["baseline_key"]
            baseline = item.properties.get(baseline_key)
            if baseline is None:
                raise ValueError(
                    f"Item {item.id!r} lacks an offset for {key} "
                    f"and the processing baseline {baseline_key!r}"
                )
            band.offset = -0.1 if float(baseline) >= 4 else 0.0

        return band


def latest_per_acquisition(
    items: list[pystac.Item], provider: Sentinel2Provider
) -> list[pystac.Item]:
    """Prefer the highest baseline, then the most recent generation on a tie."""
    latest = {}
    for item in items:
        props = item.properties
        tile = props.get(provider["tile_key"])
        acquisition = (props.get("platform"), tile, item.datetime)
        baseline = props.get(provider["baseline_key"]) or ""

        # Keep an Item on its own when the catalog cannot identify its baseline.
        key = item.id if None in acquisition or not baseline else acquisition

        # The catalogs use zero-padded NN.NN baselines and UTC generation times.
        rank = (baseline, props.get(provider["generation_key"]) or "")
        if key not in latest or rank > latest[key][0]:
            latest[key] = (rank, item)

    return [item for _, item in latest.values()]
