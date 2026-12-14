"""What STAC says of a whole raster: its Collection and declared extensions."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from .base import AttrsGroup, JsonAttr


class StacCollection(AttrsGroup):
    """Retain the source Collection and declared STAC extensions.

    Pass `stamps=["collection"]` to `gs.stac.load_dataset` to store the
    linked Collection and extension schema URLs in the Dataset's root attrs.
    Each field is JSON text, which NetCDF, Zarr and GeoTIFF tags can hold.
    Item properties live on coordinates marked `stac_property`.

    Attributes:
        collection: The Collection as its STAC JSON, with no links.
        extensions: Schema URIs the Items declare, which the properties need.

    Examples:
        >>> StacCollection.from_attrs(scene.attrs).collection["id"]
        'sentinel-2-l2a'
    """

    collection: JsonAttr[dict[str, Any]] | None = Field(
        default=None,
        validation_alias="stac_collection",
        serialization_alias="stac_collection",
    )
    extensions: JsonAttr[list[str]] | None = Field(
        default=None,
        validation_alias="stac_extensions",
        serialization_alias="stac_extensions",
    )


class StacProperty(AttrsGroup):
    """Mark a coordinate as one STAC Item property.

    It lives on the coordinate's own attrs, so the mark follows the coordinate
    through selection and formats that preserve the coordinate.

    Attributes:
        name: The STAC property name, such as "eo:cloud_cover".

    Examples:
        >>> StacProperty(name="platform").to_attrs()
        {'stac_property': 'platform'}
    """

    name: str = Field(
        validation_alias="stac_property",
        serialization_alias="stac_property",
    )
