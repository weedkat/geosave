"""Load Sentinel-1 terrain-corrected backscatter from Planetary Computer."""

from dataclasses import dataclass

from geosave.geodata.stac.search.api import StacClient

from ..base import StacProduct, StacProvider

POLARIZATIONS = ("VV", "VH", "HH", "HV")

# Fill of the float32 backscatter rasters.
NODATA = -32768.0

PLANETARY_COMPUTER = StacProvider(
    open_client=StacClient.planetary_computer,
    collection="sentinel-1-rtc",
    stac_cfg={
        "assets": {"*": {"data_type": "float32", "nodata": NODATA}},
        "aliases": {band: band.lower() for band in POLARIZATIONS},
    },
)


@dataclass(kw_only=True)
class Sentinel1RTC(StacProduct):
    """Sentinel-1 RTC from Planetary Computer, with gamma0 backscatter in linear power.

    Args:
        bands: Ordered polarizations, e.g. VV and VH.
        resolution: Pixel size in destination CRS units.
        crs: Destination CRS. None uses the region's UTM zone.
        resampling: Override bilinear backscatter resampling for all or selected bands.
        chunks: Dask chunks. Defaults to one date and 1024 pixels per side.
        filter: CQL2 text to narrow a search.
        sortby: STAC sort fields with optional signs.
        max_items: Maximum number of search results.
        limit: Server page size hint.
        groupby: ODC grouping. Defaults to "solar_day". Use "id" to keep Items separate.
        with_properties: Item properties to keep as time coordinates.
    """

    name = "Sentinel-1 RTC"
    description = "Terrain-flattened gamma0 backscatter in linear power"
    available_bands = POLARIZATIONS
    default_resampling = {"*": "bilinear"}

    resolution: float | None = 10.0

    @property
    def provider_config(self) -> StacProvider:
        """Planetary Computer RTC collection."""
        return PLANETARY_COMPUTER

    @property
    def stamps(self) -> tuple[str, ...]:
        """Keep raster metadata and requested Item properties on each grid."""
        return ("raster", "properties")
