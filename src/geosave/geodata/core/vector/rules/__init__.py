"""Validation-only callables for GeoDataFrames and their rows.

A rule inspects a table and raises VectorValidationError naming the rows and
the fix. It does not change rows or open assets. A row accessor checks its
row as a one-row table, so tables and rows share every rule.

vector.py   any vector: valid_geometry, dated, wgs84_geometry
catalog.py  STAC Item tables: stac_items, stac_collections, one_collection,
            plain_features
"""

from collections.abc import Callable

import geopandas as gpd

type Rule = Callable[[gpd.GeoDataFrame], None]
"""A check of a table that raises VectorValidationError when the table breaks it."""
