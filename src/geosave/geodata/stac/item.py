"""Build PySTAC Items from dated regions and existing assets."""

from __future__ import annotations

import json
from datetime import datetime
from typing import TYPE_CHECKING, Any, Self, cast

import numpy as np
import pandas as pd
import pystac
from pystac.utils import datetime_to_str

from geosave.geodata.conventions import DATETIME, END_DATETIME, START_DATETIME

if TYPE_CHECKING:
    from geosave.geodata.region.region import GeoRegion
    from geosave.typing import StorageOptions, URLPath


class StacItem(pystac.Item):
    """A PySTAC Item built from a dated region.

    Use `add_asset` for any PySTAC asset or `add_raster_asset` to read
    metadata from an existing GeoTIFF.

    Examples:
        >>> item = StacItem.from_region(region, id="20250601")
        >>> item.add_raster_asset("image", href="s3://bucket/20250601/image.tif")
        <Asset href=s3://bucket/20250601/image.tif>
    """

    @classmethod
    def from_region(
        cls,
        region: GeoRegion,
        *,
        id: str,
        properties: dict[str, Any] | None = None,
    ) -> Self:
        """Create the Item covering a region, without assets.

        The region's extent, in WGS84, is the footprint. An instant becomes
        the Item datetime. A longer timespan becomes `start_datetime` and
        `end_datetime`, with no datetime. Times with an offset are converted
        to UTC. Times without an offset are interpreted as UTC.

        Args:
            region: Footprint and timespan of the observation. Use
                `raster.gs.region` for the raster's grid footprint.
            id: Item id.
            properties: Additional JSON properties. `created` and `updated`
                accept datetimes or ISO timestamps and are stored in UTC.
                The region supplies the observation time.

        Returns:
            Item ready for assets.

        Raises:
            ValueError: The region is timeless, a property restates the
                observation time, or a property cannot be stored in the Item.

        Examples:
            >>> item = StacItem.from_region(scene.gs.region, id="20250601")

            >>> item.to_dict()["properties"]["datetime"]
            '2025-06-01T10:30:00Z'
        """
        if region.timespan is None:
            raise ValueError(f"Item {id!r} needs a region with a timespan")

        start = _timestamp(region.timespan[0])
        end = _timestamp(region.timespan[1])

        item_properties = {}
        for key, value in (properties or {}).items():
            if key in (DATETIME, START_DATETIME, END_DATETIME):
                raise ValueError(f"The region already supplies {key!r}")

            item_properties[key] = _property_value(key, value)

        item_datetime = start
        if start != end:
            item_datetime = None
            item_properties[START_DATETIME] = datetime_to_str(start)
            item_properties[END_DATETIME] = datetime_to_str(end)

        footprint = region.extent.to_crs("EPSG:4326")
        return cls(
            id=id,
            geometry=footprint.json,
            bbox=list(footprint.boundingbox),
            datetime=item_datetime,
            properties=item_properties,
        )

    def add_raster_asset(
        self,
        key: str,
        href: URLPath,
        *,
        roles: list[str] | None = None,
        media_type: str | None = None,
        title: str | None = None,
        with_proj: bool = True,
        with_raster: bool = True,
        with_eo: bool = False,
        storage_options: StorageOptions | None = None,
    ) -> pystac.Asset:
        """Read a GeoTIFF's metadata and link the existing file to this Item.

        Args:
            key: Asset key on this Item.
            href: Local path or URL of the file.
            roles: Asset roles, defaulting to `["data"]`.
            media_type: Override the GeoTIFF or COG media type.
            title: Asset title. Defaults to a single band's `long_name`.
            with_proj: Include the file's grid as `proj:*` fields.
            with_raster: Include stored dtype, packing, units and class metadata.
            with_eo: Include band names and available spectral metadata.
            storage_options: Filesystem options for reading the file.

        Returns:
            The attached asset with an absolute href.

        Raises:
            RasterValidationError: The requested projection has no valid grid or CRS.
            ValueError: The file's band metadata cannot be represented.

        Examples:
            >>> item.add_raster_asset("image", "image.tif", with_eo=True)
        """
        from geosave.geodata.raster.io.geotiff import open_geotiff
        from geosave.geodata.raster.rules import common
        from geosave.geodata.stac.raster.assets import attach_raster

        with open_geotiff(href, storage_options=storage_options) as raster:
            if with_proj:
                raster.gs.validate(common.georeferenced)
            if media_type is None:
                media_type = (
                    pystac.MediaType.COG
                    if raster.encoding["is_cog"]
                    else pystac.MediaType.GEOTIFF
                )
            return attach_raster(
                self,
                key,
                raster,
                raster.encoding["source"],
                roles=roles,
                media_type=media_type,
                title=title,
                with_proj=with_proj,
                with_raster=with_raster,
                with_eo=with_eo,
            )


def _timestamp(value: Any) -> pd.Timestamp:
    """Normalize declared observation metadata without changing its instant."""
    stamp = pd.Timestamp(value)
    if stamp is pd.NaT:
        raise ValueError("Observation metadata cannot contain NaT")
    stamp = cast("pd.Timestamp", stamp)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _property_value(key: str, value: Any) -> Any:
    """Convert a marked or explicit value to the JSON representation of an Item."""
    if key in ("created", "updated"):
        if isinstance(value, str):
            value = pd.to_datetime(value, format="ISO8601", utc=True)
        if not isinstance(value, (datetime, np.datetime64)):
            raise ValueError(f"Expected a datetime or ISO timestamp for {key!r}")

    if isinstance(value, (datetime, np.datetime64)):
        return datetime_to_str(_timestamp(value))

    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid STAC property {key!r}: {error}") from error

    return value
