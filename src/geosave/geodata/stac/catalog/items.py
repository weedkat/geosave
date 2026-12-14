"""Convert between catalog rows and native PySTAC Items."""

from __future__ import annotations

from collections.abc import Mapping
from copy import copy
from datetime import datetime
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import pandas as pd
import pystac
import shapely

from geosave.geodata.conventions import GEOMETRY
from geosave.geodata.utils.storage import create_upath

from .collections import read_collections
from .layout import ABSOLUTE_HREF, to_arrow

if TYPE_CHECKING:
    from geosave.typing import URLPath

type ItemJSON = dict[str, Any]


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
        if ABSOLUTE_HREF.match(href):
            continue
        if source is None:
            raise ValueError(
                f"Item {record['id']!r}: asset {key!r} has the relative href "
                f"{href!r} and the Item states no self href to resolve it against"
            )
        if path is None:
            path = create_upath(source).absolute()
        asset["href"] = str(path.joinuri(href))


def items_from_table(rows: gpd.GeoDataFrame) -> list[pystac.Item]:
    """Decode validated catalog rows in order using the table's CRS and footer."""
    from stac_geoparquet.arrow import stac_table_to_items

    if rows.empty:
        return []

    collections = read_collections(rows.attrs)
    records = stac_table_to_items(to_arrow(rows))
    return [item_from_record(record, collections) for record in records]


def item_from_row(row: pd.Series) -> pystac.Item:
    """Decode a single WGS84 row, which no longer has its table's Arrow schema."""
    from stac_geoparquet import to_dict

    record = to_dict(row.to_dict())
    geometry = row[GEOMETRY]
    record["bbox"] = None if geometry is None else shapely.bounds(geometry).tolist()
    return item_from_record(record, read_collections(row.attrs))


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

    if item.collection_id is not None and item.collection_id in collections_by_id:
        item.set_collection(collections_by_id[item.collection_id])

    return item
