"""Stamp each loaded band with its declared STAC Raster packing and units."""

from collections.abc import Mapping, Sequence

import pystac
import xarray as xr
from odc.stac import ConversionConfig

from geosave.geodata.raster.attrs import CFPacking
from geosave.geodata.stac.extensions import raster
from .sources import ItemBands, resolve_sources


def stamp_nodata(
    ds: xr.Dataset,
    items: Sequence[pystac.Item],
    stac_cfg: ConversionConfig | None = None,
) -> xr.Dataset:
    """Write each raster band's effective ODC output nodata as its CF fill value."""
    bands = {}

    for name, band in ds.data_vars.items():
        fill = band.attrs.get("nodata")
        if fill is None or band.gs.spatial_dims is None:
            continue

        bands[name] = band.gs.write_nodata(fill)

    return ds.assign(bands)


def stamp_raster(
    ds: xr.Dataset,
    items: Sequence[pystac.Item],
    stac_cfg: ConversionConfig | None = None,
) -> xr.Dataset:
    """Write the scale, offset and unit declared for each loaded band.

    A variable has one scale and offset for all its pixels, including pixels
    fused from several Items. Its fill comes from the loaded variable.

    Raises:
        ValueError: Items supplying the same band use different scale or offset.
    """
    stamped = {}
    for name, sources in resolve_sources(ds, items, stac_cfg).items():
        stamped[name] = stamp_raster_band(ds[name], read_band_attrs(sources))

    return ds.assign(stamped)


def read_band_attrs(sources: ItemBands) -> dict[pystac.Item, raster.RasterAttrs]:
    """Read each source's packing and units for one resolved ODC band."""
    return {
        item: raster.read_attrs(item.assets[key], position - 1)
        for item, (key, position) in sources.items()
    }


def stamp_raster_band(
    band: xr.DataArray, declarations: Mapping[pystac.Item, raster.RasterAttrs]
) -> xr.DataArray:
    """Apply one conversion to the band and keep units when sources agree."""
    units = set()
    expected = None
    for item, fields in declarations.items():
        conversion = fields.get("scale_factor", 1.0), fields.get("add_offset", 0.0)
        if expected is not None and conversion != expected:
            raise ValueError(
                f"band {band.name!r} has incompatible source scale/offset: "
                f"{expected} and {conversion} in Item {item.id!r}; "
                "load and decode the sources separately before combining them"
            )
        expected = conversion
        if "units" in fields:
            units.add(fields["units"])

    if expected is None:
        return band

    scale, offset = expected
    attrs = CFPacking(scale_factor=scale, add_offset=offset).to_attrs()
    if len(units) == 1:
        attrs["units"] = units.pop()
    return band.assign_attrs({**attrs, **band.attrs})
