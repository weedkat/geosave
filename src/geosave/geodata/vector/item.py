"""The `stac` accessor of one row selected from an Item table."""

from __future__ import annotations

from collections.abc import Mapping
from copy import copy
from datetime import datetime
from typing import TYPE_CHECKING, Any

import pandas as pd
import shapely

from geosave.geodata.conventions import GEOMETRY
from geosave.geodata.io.storage import create_upath

from .rules import Rule
from .rules import catalog as catalog_rules
from .rules import features as feature_rules
from .utils.collections import read_collections

if TYPE_CHECKING:
    import pystac

    from geosave.typing import URLPath

type ItemJSON = dict[str, Any]


@pd.api.extensions.register_series_accessor("stac")
class GeoItem:
    """Convert one STAC Item row of a catalog.

    The `gs` accessor checks the row as a one-row table, so a row and its
    catalog share the same rules for Item columns and assets.

    Examples:
        >>> row = catalog.iloc[0]
        >>> scene = stac.load_dataset([row.stac.to_item()], chunks={})
    """

    def __init__(self, row: pd.Series) -> None:
        """Bind the accessor to one row; `row.gs` refuses a Series without geometry."""
        self._row = row

    def validate(self, *rules: Rule) -> None:
        """Check the Item columns, then each rule in order.

        Args:
            *rules: Rules the operation adds.

        Raises:
            AttributeError: The Series is not a vector row.
            VectorValidationError: A rule is broken; the error names this row.
        """
        self._row.gs.validate(catalog_rules.required_item_columns, *rules)

    def to_item(self) -> pystac.Item:
        """Convert one WGS84 row to a native pystac Item.

        A row loses its table's CRS. For a projected catalog, use
        `catalog.iloc[[i]].stac.to_items()[0]` to reproject the geometry
        while the CRS is still known.

        Returns:
            The Item, with absolute asset hrefs and its Collection linked
            where the table defines it.

        Raises:
            VectorValidationError: The row lacks Item fields or absolute asset hrefs, or its
                coordinates fall outside longitude and latitude ranges.

        Examples:
            >>> catalog.iloc[0].stac.to_item().id
            '20250601T103000'
        """
        from stac_geoparquet import to_dict

        self.validate(
            feature_rules.wgs84_compatible, catalog_rules.absolute_asset_hrefs
        )
        record = to_dict(self._row.to_dict())
        geometry = self._row[GEOMETRY]
        record["bbox"] = None if geometry is None else shapely.bounds(geometry).tolist()
        return item_from_record(record, read_collections(self._row.attrs))


def to_item_dict(item: pystac.Item) -> ItemJSON:
    """Return an Item's STAC JSON as a table stores it, without changing the Item.

    Asset hrefs are absolute, and links naming no document are left out: the
    table's footer carries the Collection.

    Raises:
        ValueError: An asset href is relative and the Item states no self href.
    """
    if "collection" in item.properties:
        raise ValueError(
            "A property named 'collection' would become the Item's collection ID"
        )

    # PySTAC writes datetime into the properties during serialization.
    snapshot = copy(item)
    snapshot.properties = item.properties.copy()

    # Transforming link hrefs reads a searched Item's API root over HTTP.
    item_dict = snapshot.to_dict(include_self_link=False, transform_hrefs=False)
    resolve_item_hrefs(item_dict, item.get_self_href())

    located_links = []
    for link in item_dict["links"]:
        if link.get("href"):
            located_links.append(link)
    item_dict["links"] = located_links
    return item_dict


def resolve_item_hrefs(record: ItemJSON, source: URLPath | None) -> None:
    """Resolve a STAC record's relative assets against its Item or table file in place."""
    path = None
    for key, asset in record["assets"].items():
        href = asset["href"]
        if catalog_rules.ABSOLUTE_HREF.match(href):
            continue
        if source is None:
            raise ValueError(
                f"Item {record['id']!r}: asset {key!r} has the relative href "
                f"{href!r} and the Item states no self href to resolve it against"
            )
        if path is None:
            path = create_upath(source).absolute()
        asset["href"] = str(path.joinuri(href))


def item_from_record(
    record: ItemJSON,
    collections_by_id: Mapping[str, pystac.Collection],
) -> pystac.Item:
    """Build a pystac Item from the JSON dict stac-geoparquet makes of one row.

    Args:
        record: One row as `stac_geoparquet.to_dict` or
            `stac_table_to_items` returns it.
        collections_by_id: The table's Collections; the Item links to its own.

    Returns:
        New Item without the properties the row leaves empty.
    """
    import pystac

    stated_properties = {}
    for key, value in record["properties"].items():
        # A table holds every collection's fields; the ones this Item's
        # collection lacks are empty.
        if value is None:
            continue
        # A row holds dates as Timestamps; a JSON Item states them as text.
        if isinstance(value, datetime):
            value = value.isoformat()
        stated_properties[key] = value
    # stac-geoparquet makes type and version optional; a JSON Item needs them.
    item = pystac.Item.from_dict(
        {
            "type": "Feature",
            "stac_version": pystac.get_stac_version(),
            **record,
            "properties": stated_properties,
        }
    )

    # Arrow uses one struct for every band in a list. A field such as the
    # wavelength or unit of one band appears as null on bands that omit it.
    for asset in item.assets.values():
        for key in ("bands", "eo:bands", "raster:bands"):
            if bands := asset.extra_fields.get(key):
                asset.extra_fields[key] = [
                    {field: value for field, value in band.items() if value is not None}
                    for band in bands
                ]

    if item.collection_id is not None and item.collection_id in collections_by_id:
        item.set_collection(collections_by_id[item.collection_id])

    return item
