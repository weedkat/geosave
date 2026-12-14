"""How a raster draws: its RGB composite."""

from __future__ import annotations

from pydantic import Field, field_validator

from .base import AttrsGroup, JsonAttr


class Display(AttrsGroup):
    """Say which variables draw red, green and blue, independently of any file format.

    It lives on a Dataset's attrs. The GeoTIFF writer maps it to GDAL colour
    interpretations. Class colours are `CFFlags.color_hints`, per variable.

    Attributes:
        rgb: Three distinct data variables drawing red, green and blue, in that order.

    Examples:
        >>> attrs.Display.from_attrs(ds.attrs).rgb
        ['B04', 'B03', 'B02']
    """

    rgb: JsonAttr[list[str]] | None = Field(default=None, min_length=3, max_length=3)

    @field_validator("rgb")
    @classmethod
    def _distinct_channels(cls, channels: list[str] | None) -> list[str] | None:
        if channels is not None and len(set(channels)) != len(channels):
            raise ValueError(f"RGB requires three distinct variables, got {channels}")

        return channels
