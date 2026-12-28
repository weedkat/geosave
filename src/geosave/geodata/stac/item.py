"""Build one PySTAC Item from a region or an xarray observation."""

from __future__ import annotations

import json
from datetime import datetime
from typing import TYPE_CHECKING, Any, Self

import numpy as np
import pystac
from pystac.utils import datetime_to_str

from geosave.geodata.conventions import (
    DATETIME,
    DEFAULT_ITEM_ID_FORMAT,
    END_DATETIME,
    START_DATETIME,
    TIME_COORDINATE,
)
from geosave.geodata.io.storage import create_upath
from geosave.geodata.region.region import GeoRegion
from geosave.utils.datetime import utc_timestamp

if TYPE_CHECKING:
    import xarray as xr
    from odc.geo.geobox import GeoBox

    from geosave.geodata.io.raster.rasterio import COGWriteOptions
    from geosave.typing import Raster, StorageOptions, URLPath


class StacItem(pystac.Item):
    """One observation with a footprint, dates, properties and linked assets.

    Start with `from_region`, `from_da` or `from_ds`. The xarray constructors
    can also save the observation as COGs. Attach existing GeoTIFFs with
    `add_geotiff_asset` or use `add_asset` for any PySTAC asset.

    Examples:
        >>> item = StacItem.from_region(region, format_id="20250601")
        >>> item.add_geotiff_asset("image", href="s3://bucket/20250601/image.tif")
        <Asset href=s3://bucket/20250601/image.tif>
    """

    @classmethod
    def from_region(
        cls,
        region: GeoRegion,
        *,
        format_id: str = DEFAULT_ITEM_ID_FORMAT,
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
            format_id: Fixed ID or `GeoRegion.format` template. Dates are in
                UTC. The default combines the centroid's MGRS square, WGS84
                longitude and latitude, and the start time to the second.
            properties: Additional JSON properties. `created` and `updated`
                accept datetimes or ISO timestamps and are stored in UTC.
                The region supplies the observation time.

        Returns:
            Item ready for assets.

        Raises:
            ValueError: The region is timeless, a property restates the
                observation time, or a property cannot be stored in the Item.

        Examples:
            >>> item = StacItem.from_region(scene.gs.region, format_id="20250601")

            >>> item.to_dict()["properties"]["datetime"]
            '2025-06-01T10:30:00Z'
        """
        return cls._build(region, format_id, properties)

    @classmethod
    def _build(
        cls,
        region: GeoRegion,
        format_id: str,
        properties: dict[str, Any] | None,
        *,
        geobox: GeoBox | None = None,
    ) -> Self:
        """Use the observation's UTC dates for both its ID and STAC fields."""
        if region.timespan is None:
            raise ValueError("A STAC Item needs a region with a timespan")

        start, end = map(utc_timestamp, region.timespan)
        instant = start == end

        grid_fields = {}
        if geobox is not None:
            grid_fields = {
                "width": geobox.boundingbox.span_x,
                "height": geobox.boundingbox.span_y,
                "res": abs(geobox.resolution.x),
            }
        item_id = region.format(format_id, **grid_fields)

        item_properties = dict(properties or {})
        for key, value in item_properties.items():
            if key in (DATETIME, START_DATETIME, END_DATETIME):
                raise ValueError(f"The region already supplies {key!r}")

            is_datetime = isinstance(value, (datetime, np.datetime64))
            if is_datetime or key in ("created", "updated"):
                item_properties[key] = datetime_to_str(utc_timestamp(value))

        try:
            json.dumps(item_properties, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid STAC properties for Item {item_id!r}: {error}"
            ) from error

        footprint = region.extent.to_crs("EPSG:4326")
        return cls(
            id=item_id,
            geometry=footprint.json,
            bbox=list(footprint.boundingbox),
            datetime=start if instant else None,
            start_datetime=None if instant else start,
            end_datetime=None if instant else end,
            properties=item_properties,
        )

    @classmethod
    def from_da(
        cls,
        da: xr.DataArray,
        *,
        format_id: str = DEFAULT_ITEM_ID_FORMAT,
        key: str | None = None,
        save_to: URLPath | None = None,
        overwrite: bool = False,
        cog_options: COGWriteOptions | None = None,
    ) -> Self:
        """Describe one DataArray observation and optionally save one COG.

        Args:
            da: Dated array. Select one observation with `isel(time=i)` for
                a series. A labelled `band` axis becomes bands in one file.
            format_id: Fixed ID or `GeoRegion.format` template as in
                `from_region`. The raster grid also supplies `res`.
            key: Asset key and filename stem. Defaults to the array name
                or `"data"` for an unnamed array.
            save_to: Directory for `<item.id>/<key>.tif`. Omit to leave
                pixels lazy and create the Item without assets.
            overwrite: Replace an existing COG at the destination.
            cog_options: Creation options passed to `da.gs.to_cog`.

        Returns:
            Item with the footprint, dates and the saved asset if requested.

        Examples:
            >>> item = StacItem.from_da(scene.red, save_to="assets")
            >>> image = StacItem.from_da(scene.gs.to_array(), key="image", save_to="assets")
        """
        item = cls._from_xarray(da, format_id)
        if save_to is not None:
            from geosave.geodata.stac.assets.geotiff import write_cog_assets

            if key is None:
                key = str(da.name) if da.name is not None else "data"
            write_cog_assets(
                item, {key: da}, save_to, overwrite=overwrite, cog_options=cog_options
            )
        return item

    @classmethod
    def from_ds(
        cls,
        ds: xr.Dataset,
        *,
        format_id: str = DEFAULT_ITEM_ID_FORMAT,
        save_to: URLPath | None = None,
        overwrite: bool = False,
        cog_options: COGWriteOptions | None = None,
    ) -> Self:
        """Describe one Dataset observation and optionally save a COG per spatial variable.

        When saving, the COGs for this observation are staged locally until
        all their metadata has been accepted. Each file is then published
        separately.

        Args:
            ds: Dated Dataset. Select one observation with `isel(time=i)`
                for a series. A length-one time axis is also accepted.
            format_id: Fixed ID or `GeoRegion.format` template as in
                `from_region`. The raster grid also supplies `res`.
            save_to: Directory for `<item.id>/<variable>.tif`. Omit to
                leave pixels lazy and create the Item without assets.
            overwrite: Replace existing COGs at the destination.
            cog_options: Creation options passed to each `.gs.to_cog` call.

        Returns:
            Item with the footprint, dates and any saved assets keyed by variable
            name. The Dataset's title, summary, keywords and license become
            Item properties.

        Examples:
            >>> item = StacItem.from_ds(series.isel(time=0), save_to="assets")
        """
        item = cls._from_xarray(ds, format_id)
        if save_to is not None:
            from geosave.geodata.stac.assets.geotiff import write_dataset_cogs

            write_dataset_cogs(
                item, ds, save_to, overwrite=overwrite, cog_options=cog_options
            )
        return item

    @classmethod
    def _from_xarray(cls, raster: Raster, format_id: str) -> Self:
        """Read a single observation's metadata without loading raster values."""
        if TIME_COORDINATE in raster.dims:
            if raster.sizes[TIME_COORDINATE] != 1:
                raise ValueError(
                    "A STAC Item describes one observation. Select it with isel(time=i)."
                )
            raster = raster.isel({TIME_COORDINATE: 0})

        item = cls._build(raster.gs.region, format_id, None, geobox=raster.gs.geobox)

        # A stacked array carries its Dataset's attrs, so both kinds are read here.
        attrs = raster.attrs
        common = item.common_metadata
        common.title = attrs.get("title")
        common.description = attrs.get("summary")
        common.license = attrs.get("license")
        if (keywords := attrs.get("keywords")) is not None:
            common.keywords = [word.strip() for word in keywords.split(",")]

        return item

    def add_geotiff_asset(
        self,
        key: str,
        href: URLPath,
        *,
        roles: list[str] | None = None,
        media_type: str | None = None,
        title: str | None = None,
        with_proj: bool = True,
        with_raster: bool = True,
        with_eo: bool = True,
        storage_options: StorageOptions | None = None,
    ) -> pystac.Asset:
        """Link a stored GeoTIFF or COG to the Item without reading raster values.

        Each asset keeps its own grid. The Item retains its original
        observation footprint and time.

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
            ValueError: The file is not a GeoTIFF or its band metadata cannot
                be represented.

        Examples:
            >>> image = item.add_geotiff_asset("image", "image.tif")
            >>> scl = item.add_geotiff_asset("scl", "scl.tif")
        """
        from geosave.geodata.io.raster.rasterio import open_geotiff_metadata
        from geosave.geodata.stac.assets.geotiff import add_asset

        path = create_upath(href, storage_options)
        return add_asset(
            self,
            key,
            path,
            open_geotiff_metadata(path),
            roles=roles,
            media_type=media_type,
            title=title,
            with_proj=with_proj,
            with_raster=with_raster,
            with_eo=with_eo,
        )
