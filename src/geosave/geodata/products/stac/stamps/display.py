"""Derive display titles and RGB band choices from loaded STAC assets."""

from collections.abc import Sequence

import pystac
import xarray as xr
from odc.stac import ConversionConfig

from geosave.geodata.stac.extensions import eo
from .sources import resolve_sources


def stamp_title(
    ds: xr.Dataset,
    items: Sequence[pystac.Item],
    stac_cfg: ConversionConfig | None = None,
) -> xr.Dataset:
    """Name a one-band asset after its title when its band has no description."""
    stamped = {}
    for name, sources in resolve_sources(
        ds, items, stac_cfg, single_band_only=True
    ).items():
        titles = set()
        for item, (key, position) in sources.items():
            asset = item.assets[key]
            if not asset.title:
                continue

            band = eo.read_band(asset, position - 1)
            if band.description is None:
                titles.add(asset.title)

        if len(titles) == 1 and "long_name" not in ds[name].attrs:
            stamped[name] = ds[name].assign_attrs(long_name=titles.pop())

    return ds.assign(stamped)


def stamp_rgb(
    ds: xr.Dataset,
    items: Sequence[pystac.Item],
    stac_cfg: ConversionConfig | None = None,
) -> xr.Dataset:
    """State the true-colour composite the bands' STAC common names identify.

    The first band for each colour is used. A band with conflicting colour
    declarations is skipped, and a composite requires red, green and blue.
    """
    names_by_colour = {}
    for name, sources in resolve_sources(ds, items, stac_cfg).items():
        colours = set()
        for item, (key, position) in sources.items():
            colour = eo.read_band(item.assets[key], position - 1).common_name
            if colour is not None:
                colours.add(colour)

        if len(colours) != 1:
            continue
        colour = colours.pop()
        if colour in ("red", "green", "blue"):
            names_by_colour.setdefault(colour, name)

    if len(names_by_colour) < 3:
        return ds

    return ds.gs.write_rgb(
        names_by_colour["red"], names_by_colour["green"], names_by_colour["blue"]
    )
