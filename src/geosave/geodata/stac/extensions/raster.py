"""Raster extension: a band's stored type, fill, packing and unit."""

from __future__ import annotations

from collections.abc import Iterable
from math import isfinite

import pystac
from pystac.extensions.raster import (
    AssetRasterExtension,
    DataType,
    NoDataStrings,
    RasterBand,
    RasterExtension,
)


def build_band(
    dtype: str,
    *,
    nodata: int | float | None,
    scale: float,
    offset: float,
    unit: str | None,
) -> RasterBand:
    """Translate a stored band's numeric metadata to STAC Raster fields."""
    fill = (
        NoDataStrings(str(nodata))
        if isinstance(nodata, float) and not isfinite(nodata)
        else nodata
    )

    return RasterBand.create(
        nodata=fill,
        data_type=DataType(dtype) if dtype in DataType else DataType.OTHER,
        scale=None if scale == 1 else scale,
        offset=None if offset == 0 else offset,
        unit=unit,
    )


def read_band(asset: pystac.Asset, index: int = 0) -> RasterBand:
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


def read_calibration(
    name: str,
    bands: Iterable[RasterBand],
    *,
    scale_override: float | None = None,
    offset_override: float | None = None,
) -> tuple[float, float, str | None]:
    """Check for one conversion across bands after any scale or offset override."""
    conversions = set()
    units = set()
    for band in bands:
        scale = band.scale if scale_override is None else scale_override
        offset = band.offset if offset_override is None else offset_override
        conversions.add(
            (1.0 if scale is None else scale, 0.0 if offset is None else offset)
        )
        if band.unit is not None:
            units.add(band.unit)

    if len(conversions) != 1:
        raise ValueError(
            f"{name!r} has incompatible scale/offset across Items: "
            f"{sorted(conversions)}. Load and decode them separately."
        )

    scale, offset = conversions.pop()
    return scale, offset, units.pop() if len(units) == 1 else None


def write_asset(asset: pystac.Asset, bands: list[RasterBand]) -> None:
    """Write storage bands and declare their schema on the owner."""
    RasterExtension.ext(asset, add_if_missing=True).bands = bands
