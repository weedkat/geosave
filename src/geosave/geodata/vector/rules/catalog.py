"""Rules for identifying, converting, loading and publishing STAC Item rows."""

from __future__ import annotations

import re
from collections.abc import Iterable

import geopandas as gpd
import pandas as pd

from geosave.errors import VectorValidationError
from geosave.geodata.vector.rules import Rule
from geosave.geodata.vector.utils.arrow import read_assets
from geosave.geodata.vector.utils.collections import FOOTER_KEY

# The columns every STAC Item row has, as stac-geoparquet names them.
ITEM_COLUMNS = ("id", "links", "assets", "stac_extensions")
# Both a URI with its own scheme and a rooted file path stand on their own.
ABSOLUTE_HREF = re.compile(r"^([A-Za-z][A-Za-z0-9+.-]*:|/)")


# Where Item tables come from, for messages that ask for one.
ITEM_SOURCES = (
    "Build Item tables with stac.create_catalog, StacClient.search, or "
    "gs.open_vector on a stac-geoparquet file."
)


def required_item_columns(rows: gpd.GeoDataFrame) -> None:
    """Require every column stac-geoparquet lays an Item out in.

    Raises:
        VectorValidationError: A column is missing.
    """
    missing = [column for column in ITEM_COLUMNS if column not in rows]
    if missing:
        raise VectorValidationError.missing_columns(
            missing, spec="STAC Items", fix=ITEM_SOURCES
        )


def absolute_asset_hrefs(rows: gpd.GeoDataFrame) -> None:
    """Require an absolute href on every asset a row states.

    Raises:
        VectorValidationError: An asset has no href, or a relative one.
    """
    assets = read_assets(rows)
    if assets is None:
        return

    # Flattening preserves nulls on rows without assets.
    for field, asset in zip(assets.type, assets.flatten(), strict=True):
        broken = pd.Series(asset.is_valid(), index=rows.index)
        if asset.type.get_field_index("href") != -1:
            hrefs = pd.Series(
                asset.field("href"), dtype="string[pyarrow]", index=rows.index
            )
            broken &= ~hrefs.str.match(ABSOLUTE_HREF.pattern, na=False)
        if broken.any():
            raise VectorValidationError.at_rows(
                rows,
                broken,
                f"asset {field.name!r} has no absolute href",
                fix="Open the catalog file with gs.open_vector(path) to resolve "
                "relative hrefs, or supply absolute hrefs in memory.",
            )


def unique_ids_per_collection(rows: gpd.GeoDataFrame) -> None:
    """Require each Item id once within its collection.

    Raises:
        VectorValidationError: Two Items of one collection share an id.
    """
    collection = rows["collection"] if "collection" in rows else None
    item_keys = pd.DataFrame({"collection": collection, "id": rows["id"]})
    repeated = item_keys.duplicated(keep=False)
    if repeated.any():
        raise VectorValidationError.at_rows(
            rows,
            repeated,
            "Items of one collection share an id",
            fix="Give each Item its own id, or drop the duplicates.",
        )


def defined_collections(collection_ids: Iterable[str]) -> Rule:
    """Require a definition for each Collection the published rows name."""
    defined = tuple(collection_ids)

    def check(rows: gpd.GeoDataFrame) -> None:
        if "collection" not in rows:
            return
        ids = rows["collection"]
        undefined = ids.notna() & ~ids.isin(defined)
        if undefined.any():
            raise VectorValidationError.at_rows(
                rows,
                undefined,
                f"they name collections {sorted(set(ids[undefined]))} "
                "the table does not define",
                fix="Pass the Collections to create_catalog(collections=...) or "
                "to_geoparquet(collections=...).",
            )

    return check


def at_most_one_collection(rows: gpd.GeoDataFrame) -> None:
    """Allow at most one distinct collection ID across the rows.

    A missing collection column or a null ID leaves the collection unspecified.

    Raises:
        VectorValidationError: The rows name several collections.
    """
    if "collection" not in rows:
        return
    named = list(rows["collection"].dropna().unique())
    if len(named) > 1:
        first = rows["collection"] == named[0]
        raise VectorValidationError.at_rows(
            rows,
            ~first & rows["collection"].notna(),
            f"the table names several collections {named}, and the operation reads one",
            fix="Select one collection with rows[rows['collection'] == '<id>'].",
        )


def writable_as_plain_geoparquet(rows: gpd.GeoDataFrame) -> None:
    """Require rows that are not, and were not, STAC Items: no Item columns, no catalog metadata.

    Rows that kept catalog metadata but lost Item columns are a damaged
    catalog; writing them as features would drop their STAC encoding.

    Raises:
        VectorValidationError: The rows are, or were, STAC Items.
    """
    missing = [column for column in ITEM_COLUMNS if column not in rows]
    if not missing:
        raise VectorValidationError(
            "Rows are STAC Items, which plain GeoParquet would strip of their "
            "STAC encoding. Write them with rows.stac.to_geoparquet."
        )
    if FOOTER_KEY in rows.attrs:
        raise VectorValidationError.missing_columns(
            missing,
            spec="the catalog these rows' metadata describes",
            fix="Keep the Item columns and write with rows.stac.to_geoparquet, "
            f"or drop attrs[{FOOTER_KEY!r}] to write plain features.",
        )
