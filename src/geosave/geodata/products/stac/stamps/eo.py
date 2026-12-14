"""Stamp the spectral metadata declared by the STAC EO extension."""

from collections.abc import Sequence

import pystac
import xarray as xr
from odc.stac import ConversionConfig

from geosave.geodata.stac.extensions import eo
from .sources import resolve_sources


def stamp_eo(
    ds: xr.Dataset,
    items: Sequence[pystac.Item],
    stac_cfg: ConversionConfig | None = None,
) -> xr.Dataset:
    """Write the common name, wavelength, width and description of each band."""
    stamped = {}
    for name, sources in resolve_sources(ds, items, stac_cfg).items():
        statements = []
        for item, (key, position) in sources.items():
            spectral = eo.read_attrs(item.assets[key], position - 1)
            statements.append(xr.Dataset(attrs=spectral))

        agreed = xr.merge(statements, combine_attrs="drop_conflicts").attrs
        stamped[name] = ds[name].assign_attrs({**agreed, **ds[name].attrs})

    return ds.assign(stamped)
