"""Read and reconcile the Collection definitions stored with STAC Item tables."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import geopandas as gpd
    import pystac


# Key of the Collections, in `rows.attrs` and in the Parquet file metadata.
FOOTER_KEY = "stac-geoparquet"

# Links that place a Collection in a catalog tree do not define it.
NAVIGATION_RELS = ("self", "root", "parent", "child", "item")


def read_collections(attrs: Mapping[Any, Any]) -> dict[str, pystac.Collection]:
    """Read the Collections carried by an Item table or a single row.

    A merge can drop the table's attrs while preserving its Item columns.
    """
    return collections_from_footer(attrs.get(FOOTER_KEY, {}))


def collections_from_footer(footer: Mapping[str, Any]) -> dict[str, pystac.Collection]:
    """Decode the Collection definitions in STAC GeoParquet metadata."""
    import pystac

    return {
        collection_id: pystac.Collection.from_dict(definition)
        for collection_id, definition in _definitions(footer).items()
    }


def _definitions(footer: Mapping[str, Any]) -> Mapping[str, dict[str, Any]]:
    if not isinstance(footer, Mapping):
        raise ValueError("catalog stac-geoparquet metadata must be a mapping")
    definitions = footer.get("collections", {})
    if not isinstance(definitions, Mapping):
        raise ValueError("catalog metadata collections must be a mapping")
    return definitions


def merge_collections(
    catalogs: Iterable[gpd.GeoDataFrame] = (),
    *,
    collections: Iterable[pystac.Collection] = (),
) -> dict[str, dict[str, Any]]:
    """Return one STAC JSON definition per Collection ID for the table or file.

    Keep the first definition, including its links. Ignore navigation links
    when checking that repeated definitions agree.

    Raises:
        ValueError: Definitions for the same ID disagree.
    """
    # Loading stored definitions into PySTAC can upgrade their STAC version.
    supplied = []
    for catalog in catalogs:
        footer = catalog.attrs.get(FOOTER_KEY, {})
        supplied.extend(_definitions(footer).values())
    supplied.extend(
        collection.to_dict(transform_hrefs=False) for collection in collections
    )

    definitions: dict[str, dict[str, Any]] = {}
    for definition in supplied:
        collection_id = definition["id"]
        if collection_id not in definitions:
            definitions[collection_id] = deepcopy(definition)
            continue

        kept = _without_navigation(definitions[collection_id])
        incoming = _without_navigation(definition)
        differing_fields = [
            field
            for field in sorted(kept.keys() | incoming.keys())
            if kept.get(field) != incoming.get(field)
        ]
        if differing_fields:
            raise ValueError(
                f"Collection {collection_id!r} disagrees on: {', '.join(differing_fields)}"
            )
    return definitions


def _without_navigation(definition: dict[str, Any]) -> dict[str, Any]:
    """Keep descriptive links when comparing Collection definitions."""
    links = [
        link
        for link in definition.get("links", [])
        if link["rel"] not in NAVIGATION_RELS
    ]
    return {**definition, "links": links}
