"""Build a catalog from native Items or combine existing catalogs."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, cast

import geopandas as gpd
import pandas as pd
import pystac

from .collections import read_collections, write_collections
from .items import to_item_dict
from .layout import ITEM_COLUMNS

if TYPE_CHECKING:
    from geosave.typing import GeoDataFrame


def create_catalog(
    items: Iterable[pystac.Item],
    *,
    collections: Iterable[pystac.Collection] = (),
) -> GeoDataFrame:
    """Lay Items out as an item table, one row per Item, as stac-geoparquet does.

    The stac-geoparquet library builds the columns. Item tables otherwise
    come from `StacClient.search`, `create_catalog` over published Items and reading a
    stac-geoparquet file.

    Args:
        items: Native PySTAC Items. A relative
            asset href is made absolute against its Item's self href.
            Inputs are not changed.
        collections: Collections the table carries beside the ones the Items
            link to, as a stac-geoparquet file's footer metadata does.

    Returns:
        Item table in WGS84, in the order given. No Items give the empty
        table, with the Item columns, that a search matching nothing returns.

    Raises:
        ValueError: Two definitions of one Collection disagree, or an asset
            href is relative and its Item states no self href, or a property
            name collides with a catalog column.

    Examples:
        >>> create_catalog(items)["id"].tolist()
        ['20250601T103000', '20250602T103000']
    """
    from stac_geoparquet.arrow import parse_stac_items_to_arrow

    item_dicts = []
    # Many Items can link to the same object. Keep distinct definitions of
    # one ID for conflict checking, but serialize each object only once.
    definitions = dict.fromkeys(collections)
    for item in items:
        link = item.get_single_link(pystac.RelType.COLLECTION)
        if link is not None and isinstance(link.target, pystac.Collection):
            definitions[link.target] = None
        item_dicts.append(to_item_dict(item))

    if item_dicts:
        arrow_table = parse_stac_items_to_arrow(
            item_dicts, drop_invalid_properties=False
        ).read_all()
        # Arrow's own column types are kept, as `open_vector` keeps them. The
        # `bbox` covering goes, as geopandas drops it on read: geometry states it.
        catalog = gpd.GeoDataFrame.from_arrow(
            arrow_table, to_pandas_kwargs={"types_mapper": pd.ArrowDtype}
        )
        del catalog["bbox"]
    else:
        catalog = gpd.GeoDataFrame(
            columns=pd.Index([*ITEM_COLUMNS, "geometry"]),
            geometry="geometry",
            crs="EPSG:4326",
        )

    write_collections(catalog, definitions)
    return cast("GeoDataFrame", catalog)


def concat_catalogs(catalogs: Sequence[gpd.GeoDataFrame]) -> GeoDataFrame:
    """Concatenate item tables, keeping every Collection their footers define.

    Rows concatenate as native GeoPandas does, which refuses differing CRSs;
    pandas drops footers that differ, so the Collections are merged here.

    Args:
        catalogs: Item tables, as `create_catalog` or reading a file returns them.

    Returns:
        One table of every row, with a fresh index and every Collection.

    Raises:
        ValueError: No table is given, or two define one Collection differently.

    Examples:
        >>> concat_catalogs([optical_rows, radar_rows]).stac.collections.keys()
        dict_keys(['optical', 'radar'])
    """
    if not catalogs:
        raise ValueError("concat_catalogs needs at least one table")

    collections = []
    for catalog in catalogs:
        collections.extend(read_collections(catalog.attrs).values())
    combined = cast("GeoDataFrame", pd.concat(catalogs, ignore_index=True))
    write_collections(combined, collections)
    return combined
