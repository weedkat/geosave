"""EO extension: what a band is called and where in the spectrum it sits."""

from __future__ import annotations

from typing import TypedDict, cast

import pystac
import xarray as xr
from pystac.extensions.eo import AssetEOExtension, Band, EOExtension

import geosave.geodata.raster.attrs as attrs


def build_band(variable: xr.DataArray) -> Band:
    """Build the EO band of one variable.

    Tools that read a catalog without opening its files, such as odc-stac,
    name a several-band asset's variables from these names.

    Args:
        variable: Named variable as `open_raster` opens it.

    Returns:
        Its band: its name, spectral facts, and `long_name` as `description`.

    Examples:
        >>> build_band(scene.red).common_name
        'red'
    """
    facts = variable.gs.spectral
    return Band.create(
        name=str(variable.name),
        common_name=None if facts is None else facts.common_name,
        center_wavelength=None if facts is None else facts.center_wavelength,
        full_width_half_max=None if facts is None else facts.full_width_half_max,
        description=variable.attrs.get("long_name"),
    )


def read_band(asset: pystac.Asset, index: int) -> Band:
    """Read EO fields from the asset and its selected band."""
    bands = AssetEOExtension(asset).bands or []
    common = asset.extra_fields.get("bands", [])
    fields = {
        key.removeprefix("eo:"): value
        for key, value in asset.extra_fields.items()
        if key.startswith("eo:")
    }
    if index < len(bands):
        fields.update(bands[index].properties)
    if index < len(common):
        for key, value in common[index].items():
            fields[key.removeprefix("eo:")] = value

    return Band(fields)


class SpectralAttrs(TypedDict, total=False):
    """Spectral and descriptive attrs translated from one EO band."""

    common_name: str
    center_wavelength: float
    full_width_half_max: float
    long_name: str


def read_attrs(asset: pystac.Asset, index: int) -> SpectralAttrs:
    """Translate an EO band's spectral facts and description into attrs."""
    band = read_band(asset, index)
    facts = attrs.EOBand.model_validate(band.properties)
    fields = cast("SpectralAttrs", facts.to_attrs())
    if band.description is not None:
        fields["long_name"] = band.description
    return fields


def write_asset(asset: pystac.Asset, bands: list[Band]) -> None:
    """Write spectral bands and declare the EO schema on the owner."""
    EOExtension.ext(asset, add_if_missing=True).bands = bands
