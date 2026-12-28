"""EO extension: what a band is called and where in the spectrum it sits."""

from __future__ import annotations

from typing import Any

import pystac
import xarray as xr
from pystac.extensions.eo import AssetEOExtension, Band, EOExtension


def build_band(
    name: str,
    *,
    description: str | None,
    common_name: str | None,
    center_wavelength: float | None,
    full_width_half_max: float | None,
) -> Band:
    """Describe a named band's spectral response and optional long name."""
    # The accessor checks the wavelengths, which PySTAC does not.
    band = xr.DataArray()
    band.gs.common_name = common_name
    band.gs.center_wavelength = center_wavelength
    band.gs.full_width_half_max = full_width_half_max
    return Band.create(name=name, description=description, **band.attrs)


def read_band(asset: pystac.Asset, index: int = 0) -> dict[str, Any]:
    """Read spectral attributes and the long name from the selected asset band."""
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

    band = xr.DataArray()
    band.gs.common_name = fields.get("common_name")
    band.gs.center_wavelength = fields.get("center_wavelength")
    band.gs.full_width_half_max = fields.get("full_width_half_max")
    band.gs.long_name = fields.get("description")
    return band.attrs


def write_asset(asset: pystac.Asset, bands: list[Band]) -> None:
    """Write spectral bands and declare the EO schema on the owner."""
    EOExtension.ext(asset, add_if_missing=True).bands = bands
