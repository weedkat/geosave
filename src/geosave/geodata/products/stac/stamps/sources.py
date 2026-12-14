"""Match raster variables to each Item's asset key and one-based band number."""

from collections.abc import Sequence

import odc.stac
import pystac
import xarray as xr
from odc.loader.types import BandKey
from odc.stac import ConversionConfig, RasterBandMetadata

type ItemBands = dict[pystac.Item, BandKey]


def resolve_sources(
    ds: xr.Dataset,
    items: Sequence[pystac.Item],
    stac_cfg: ConversionConfig | None,
    *,
    single_band_only: bool = False,
) -> dict[str, ItemBands]:
    """Look up the ODC band for variables representing a single raster plane."""
    sources: dict[str, ItemBands] = {str(name): {} for name in ds.data_vars}
    for item in items:
        metadata = odc.stac.extract_collection_metadata(item, stac_cfg)
        for name, item_bands in sources.items():
            band = metadata.get(name)
            if not isinstance(band, RasterBandMetadata) or band.extra_dims:
                continue

            key = metadata.band_key(name)
            if single_band_only and (key[0], 2) in metadata:
                continue
            item_bands[item] = key

    return {name: matches for name, matches in sources.items() if matches}
