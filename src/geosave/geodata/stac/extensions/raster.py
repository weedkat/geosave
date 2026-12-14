"""Raster extension: a band's stored type, fill, packing and unit."""

from __future__ import annotations

from math import isfinite
from typing import TypedDict

import pystac
import xarray as xr
from pystac.extensions.raster import (
    AssetRasterExtension,
    DataType,
    NoDataStrings,
    RasterBand,
    RasterExtension,
)

from geosave.geodata.raster.transform.packing import storage_dtype, storage_packing


def to_json_float(value: float) -> float:
    """Spell a float as the shortest number that reads back as its own dtype.

    A float32 scale of `1e-4` is `9.999999747378752e-05` as a Python float;
    its own shortest spelling, `1e-04`, is what a reader expects.
    """
    return float(str(value))


def build_band(variable: xr.DataArray) -> RasterBand:
    """Build the Raster band storing one variable.

    Args:
        variable: Stored or decoded pixels. Encoding supplies the written
            dtype and CF packing after decoding. No pixel is read.

    Returns:
        Its band: `data_type`, `nodata`, `scale` and `offset`, and `unit`.

    Examples:
        >>> build_band(scene.red).scale
        0.0001
    """
    packing = storage_packing(variable)
    fill = None if packing is None else packing.nodata
    if isinstance(fill, float) and not isfinite(fill):
        fill = NoDataStrings(str(fill))

    dtype = storage_dtype(variable).name

    # Packing as stored, in its own dtype, spelled as short as it reads back.
    stored = {} if packing is None else packing.to_attrs()
    scale = stored.get("scale_factor")
    offset = stored.get("add_offset")

    return RasterBand.create(
        nodata=fill,
        data_type=DataType(dtype) if dtype in list(DataType) else DataType.OTHER,
        scale=None if scale is None else to_json_float(scale),
        offset=None if offset is None else to_json_float(offset),
        unit=variable.attrs.get("units"),
    )


def read_band(asset: pystac.Asset, index: int) -> RasterBand:
    """Read the band's declarations, leaving absent scale and offset unset."""
    bands = AssetRasterExtension(asset).bands or []
    common = asset.extra_fields.get("bands", [])
    fields = {
        key.removeprefix("raster:"): value
        for key, value in asset.extra_fields.items()
        if key.startswith("raster:") or key == "unit"
    }
    if index < len(bands):
        fields.update(bands[index].properties)
    if index < len(common):
        for key, value in common[index].items():
            fields[key.removeprefix("raster:")] = value

    return RasterBand(fields)


class RasterAttrs(TypedDict, total=False):
    """CF storage attrs translated from one Raster band."""

    scale_factor: float
    add_offset: float
    units: str


def read_attrs(asset: pystac.Asset, index: int) -> RasterAttrs:
    """Keep declared values, including explicit zeros, distinct from missing fields."""
    band = read_band(asset, index)
    fields: RasterAttrs = {}
    if band.scale is not None:
        fields["scale_factor"] = band.scale
    if band.offset is not None:
        fields["add_offset"] = band.offset
    if band.unit is not None:
        fields["units"] = band.unit
    return fields


def write_asset(asset: pystac.Asset, bands: list[RasterBand]) -> None:
    """Write storage bands and declare their schema on the owner."""
    RasterExtension.ext(asset, add_if_missing=True).bands = bands
