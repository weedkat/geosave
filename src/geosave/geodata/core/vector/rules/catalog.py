"""Rules of STAC Item tables: the specs `rows.stac` operations need.

`stac_items` is the baseline every `stac` operation runs first.
"""

from __future__ import annotations

import geopandas as gpd
import pandas as pd

from geosave.geodata.errors import VectorValidationError
from geosave.geodata.stac.catalog.collections import read_collections
from geosave.geodata.stac.catalog.hrefs import ABSOLUTE_HREF
from geosave.geodata.stac.catalog.layout import FOOTER_KEY, ITEM_COLUMNS, read_assets

# Where Item tables come from, for messages that ask for one.
ITEM_SOURCES = (
    "Build Item tables with stac.create_catalog, StacClient.search, or "
    "gs.open_vector on a stac-geoparquet file."
)


def stac_items(rows: gpd.GeoDataFrame) -> None:
    """Require STAC Item rows: every Item column, absolute asset hrefs, ids unique per collection.

    Raises:
        VectorValidationError: A column is missing, an asset has no absolute
            href, or two Items of one collection share an id.
    """
    item_columns(rows)
    absolute_hrefs(rows)
    unique_ids(rows)


def item_columns(rows: gpd.GeoDataFrame) -> None:
    """Require every column stac-geoparquet lays an Item out in.

    Raises:
        VectorValidationError: A column is missing.
    """
    missing = [column for column in ITEM_COLUMNS if column not in rows]
    if missing:
        raise VectorValidationError.missing_columns(
            missing, spec="STAC Items", fix=ITEM_SOURCES
        )


def absolute_hrefs(rows: gpd.GeoDataFrame) -> None:
    """Require an absolute href on every asset a row states.

    Raises:
        VectorValidationError: An asset has no href, or a relative one.
    """
    import pyarrow.compute as pc

    assets = read_assets(rows)
    if assets is None:
        return
    # The assets column holds every key any row has; a row lacking one holds null.
    for position, field in enumerate(assets.type):
        # `struct_field` keeps a row without assets null, unlike `assets.field`.
        asset = pc.struct_field(assets, position)
        unlocated = asset.is_valid()
        if asset.type.get_field_index("href") != -1:
            hrefs = pc.struct_field(asset, "href")
            absolute = pc.match_substring_regex(hrefs, ABSOLUTE_HREF)
            unlocated = pc.and_(unlocated, pc.invert(pc.fill_null(absolute, False)))
        broken = pd.Series(unlocated.to_numpy(zero_copy_only=False), index=rows.index)
        if broken.any():
            raise VectorValidationError.at_rows(
                rows,
                broken,
                f"asset {field.name!r} has no absolute href",
                fix="Resolve relative hrefs with "
                "stac.catalog.resolve_hrefs(rows, location).",
            )


def unique_ids(rows: gpd.GeoDataFrame) -> None:
    """Require each Item id once within its collection.

    Raises:
        VectorValidationError: Two Items of one collection share an id.
    """
    collection = rows["collection"] if "collection" in rows else None
    identities = pd.DataFrame({"collection": collection, "id": rows["id"]})
    repeated = identities.duplicated(keep=False)
    if repeated.any():
        raise VectorValidationError.at_rows(
            rows,
            repeated,
            "Items of one collection share an id",
            fix="Give each Item its own id, or drop the duplicates.",
        )


def stac_collections(rows: gpd.GeoDataFrame) -> None:
    """Require a definition, in the table's footer, of every collection a row names.

    Raises:
        VectorValidationError: A row names a collection the footer lacks.
    """
    if "collection" not in rows:
        return
    defined = set(read_collections(rows.attrs))
    undefined = rows["collection"].notna() & ~rows["collection"].isin(sorted(defined))
    if undefined.any():
        raise VectorValidationError.at_rows(
            rows,
            undefined,
            f"they name collections {sorted(set(rows['collection'][undefined]))} "
            "the table does not define",
            fix="Pass the Collections to create_catalog(collections=...) or "
            "to_geoparquet(collections=...).",
        )


def one_collection(rows: gpd.GeoDataFrame) -> None:
    """Require every row to name the same collection.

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


def plain_features(rows: gpd.GeoDataFrame) -> None:
    """Require rows that are not, and were not, STAC Items: no Item columns, no catalog metadata.

    Rows that kept catalog metadata but lost Item columns are a damaged
    catalog; writing them as features would drop their STAC encoding.

    Raises:
        VectorValidationError: The rows are, or were, STAC Items.
    """
    present = [column for column in ITEM_COLUMNS if column in rows]
    if len(present) == len(ITEM_COLUMNS):
        raise VectorValidationError(
            "Rows are STAC Items, which plain GeoParquet would strip of their "
            "STAC encoding. Write them with rows.stac.to_geoparquet."
        )
    if FOOTER_KEY in rows.attrs:
        missing = [column for column in ITEM_COLUMNS if column not in rows]
        raise VectorValidationError.missing_columns(
            missing,
            spec="the catalog these rows' metadata describes",
            fix="Keep the Item columns and write with rows.stac.to_geoparquet, "
            f"or drop attrs[{FOOTER_KEY!r}] to write plain features.",
        )
