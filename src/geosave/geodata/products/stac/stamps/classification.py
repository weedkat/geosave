"""Stamp class values, labels and colours from the STAC Classification extension."""

from collections.abc import Sequence

import pystac
import xarray as xr
from odc.stac import ConversionConfig

from geosave.geodata.stac.extensions import classification
from .sources import resolve_sources


def stamp_classification(
    ds: xr.Dataset,
    items: Sequence[pystac.Item],
    stac_cfg: ConversionConfig | None = None,
) -> xr.Dataset:
    """Write the values, names and colours of each classified band."""
    stamped = {}
    for name, sources in resolve_sources(ds, items, stac_cfg).items():
        statements = []
        for item, (key, position) in sources.items():
            legend = classification.read_attrs(item.assets[key], position - 1)
            statements.append(xr.Dataset(attrs=legend))

        agreed = xr.merge(statements, combine_attrs="drop_conflicts").attrs
        stamped[name] = ds[name].assign_attrs({**agreed, **ds[name].attrs})

    return ds.assign(stamped)
