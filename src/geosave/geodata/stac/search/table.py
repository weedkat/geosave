"""Search a STAC GeoParquet table, local or remote, with rustac."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import orjson
import pyarrow as pa
import pystac
import rustac
from pystac.utils import datetime_to_str

from geosave.errors import CollectionNotFoundError
from geosave.geodata.io.storage import create_upath
from geosave.geodata.vector.catalog import create_catalog
from geosave.geodata.vector.item import (
    item_from_record,
    resolve_item_hrefs,
)
from geosave.geodata.vector.utils.collections import FOOTER_KEY, collections_from_footer

from .query import SearchParams, StacQuery

if TYPE_CHECKING:
    from geosave.typing import GeoDataFrame, URLPath


class StacTable:
    """A local or remote STAC GeoParquet table searched with rustac.

    Item properties are columns of a table, so a sort or filter names them
    without the `properties.` prefix a STAC API takes.

    Args:
        path: Parquet file as `to_geoparquet` stores it, as a path, URL, or UPath.
        duckdb: Configured rustac session, needed for a bucket behind
            credentials or a custom endpoint. None creates a session.

    Examples:
        >>> table = StacTable("samples/catalog.parquet")
        >>> table.collections()
        {'forest'}
        >>> items = table.search_items(StacQuery(collections=["forest"]))
    """

    def __init__(
        self,
        path: URLPath,
        *,
        duckdb: rustac.DuckdbClient | None = None,
    ) -> None:
        """Bind the table, reading nothing yet.

        Args:
            path: Parquet file, as a path, URL, or UPath.
            duckdb: Caller-configured rustac session, or None to create one.
        """
        # DuckDB reads the file itself, so it takes the absolute URL or path.
        self._path = create_upath(path).absolute()
        self._duckdb = duckdb if duckdb is not None else rustac.DuckdbClient()

    @property
    def patch_url(self) -> None:
        """Return None; table hrefs have no implicit provider signer."""
        return None

    def search(self, query: StacQuery | SearchParams) -> GeoDataFrame:
        """Return matching Items as a native catalog with Collection metadata."""
        items = self.search_items(query)
        # Only resolved links carry a Collection definition into the catalog.
        for item in items:
            if not item.collection_id:
                continue
            link = item.get_single_link(pystac.RelType.COLLECTION)
            if link is None or not isinstance(link.target, pystac.Collection):
                raise CollectionNotFoundError(
                    f"collection {item.collection_id!r} not found in {self._path}; "
                    "call collections() to see what it holds"
                )
        return create_catalog(items)

    def search_items(self, query: StacQuery | SearchParams) -> list[pystac.Item]:
        """Run one search over the table as pystac Items, for loaders.

        Args:
            query: Query object, or raw `rustac` search parameters.

        Returns:
            Every matching Item, its asset hrefs absolute, linked to its
            Collection where the table holds it.

        Examples:
            >>> query = StacQuery(collections=["forest"])
            >>> len(client.search_items(query.and_filter("eo:cloud_cover <= 10")))
            3
        """
        given = query.to_search_params() if isinstance(query, StacQuery) else query
        params: dict[str, Any] = dict(given)

        # rustac takes one RFC 3339 string, a range as "start/end".
        when = params.get("datetime")
        if isinstance(when, tuple):
            start, end = when
            params["datetime"] = f"{datetime_to_str(start)}/{datetime_to_str(end)}"
        elif when is not None and not isinstance(when, str):
            params["datetime"] = datetime_to_str(when)

        collections = self._read_collections()
        items = []
        for fields in self._duckdb.search(str(self._path), **params):
            resolve_item_hrefs(fields, self._path)
            items.append(item_from_record(fields, collections))
        return items

    def collections(self) -> set[str]:
        """Name the collections this table's rows belong to.

        Returns:
            Collection IDs.
        """
        return set(self._read_collections())

    def collection(self, collection: str) -> pystac.Collection:
        """Read one collection of this table.

        Args:
            collection: Collection ID.

        Returns:
            The Collection the table stores under that id, or the one rustac
            derives from its rows where the table stores none.

        Raises:
            CollectionNotFoundError: No stored Collection and no row carries
                `collection`.
        """
        found = self._read_collections()
        if collection not in found:
            raise CollectionNotFoundError(
                f"collection {collection!r} not found in {self._path}; "
                f"call collections() to see what it holds"
            )
        return found[collection]

    def _read_collections(self) -> dict[str, pystac.Collection]:
        """Read the table's collections, the stored ones over the derived.

        Returns:
            Collections keyed by id.
        """
        return self._derived_collections() | self._stored_collections()

    def _derived_collections(self) -> dict[str, pystac.Collection]:
        """Read the Collections rustac derives from the rows' `collection` ids."""
        # The spec makes the column optional; rustac fails on a table without it.
        columns = self._duckdb.query_to_table(
            "SELECT column_name FROM (DESCRIBE SELECT * FROM read_parquet(?)) "
            "WHERE column_name = 'collection'",
            [str(self._path)],
        )
        if pa.table(columns).num_rows == 0:
            return {}
        return {
            fields["id"]: pystac.Collection.from_dict(fields)
            for fields in self._duckdb.get_collections(str(self._path))
        }

    def _stored_collections(self) -> dict[str, pystac.Collection]:
        """Read the Collections a writer stored in the file metadata.

        They say more than the rows alone can. The same session reads them, so
        one configuration reaches a remote table.
        """
        metadata = self._duckdb.query_to_table(
            "SELECT value FROM parquet_kv_metadata(?) WHERE key = ?",
            [str(self._path), FOOTER_KEY],
        )
        stored = {}
        for row in pa.table(metadata).to_pylist():
            stored.update(collections_from_footer(orjson.loads(row["value"])))
        return stored
