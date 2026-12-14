"""Read and reconcile the Collection definitions stored with STAC Item tables."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, Any

from .layout import FOOTER_KEY

if TYPE_CHECKING:
    import geopandas as gpd
    import pystac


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

    if not isinstance(footer, Mapping):
        raise ValueError("catalog stac-geoparquet metadata must be a mapping")
    definitions = footer.get("collections", {})
    if not isinstance(definitions, Mapping):
        raise ValueError("catalog metadata collections must be a mapping")

    return {
        collection_id: pystac.Collection.from_dict(definition)
        for collection_id, definition in definitions.items()
    }


def write_collections(
    rows: gpd.GeoDataFrame, collections: Iterable[pystac.Collection]
) -> None:
    """Attach a snapshot of the reconciled Collections to a new catalog."""
    rows.attrs[FOOTER_KEY] = {"collections": merge_collections(collections)}


def merge_collections(
    collections: Iterable[pystac.Collection],
) -> dict[str, dict[str, Any]]:
    """Return one STAC JSON definition per Collection ID for the table or file.

    Keep the first definition, including its links. Ignore navigation links
    when checking that repeated definitions agree.

    Raises:
        ValueError: Definitions for the same ID disagree.
    """
    definitions: dict[str, dict[str, Any]] = {}
    for collection in collections:
        definition = collection.to_dict(transform_hrefs=False)
        if collection.id not in definitions:
            # PySTAC can share lists and nested metadata with the original.
            definitions[collection.id] = deepcopy(definition)
            continue

        kept = _without_navigation(definitions[collection.id])
        incoming = _without_navigation(definition)
        differing_fields = [
            field
            for field in sorted(kept.keys() | incoming.keys())
            if kept.get(field) != incoming.get(field)
        ]
        if differing_fields:
            raise ValueError(
                f"Collection {collection.id!r} disagrees on: {', '.join(differing_fields)}"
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
