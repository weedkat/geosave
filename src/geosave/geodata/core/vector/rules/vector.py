"""Rules of any vector: the specs `rows.gs` and `row.gs` operations need."""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
from odc.geo.crs import CRS
from shapely.validation import explain_validity

from geosave.geodata.core.conventions import DATETIME, END_DATETIME, START_DATETIME
from geosave.geodata.core.vector.utils.time import parse_instants, parse_timespans
from geosave.geodata.errors import VectorValidationError
from geosave.geodata.stac.catalog.layout import ITEM_COLUMNS


def valid_geometry(rows: gpd.GeoDataFrame) -> None:
    """Require a present, nonempty, valid geometry in every row, without repairing it.

    Raises:
        VectorValidationError: A geometry is missing, empty or invalid; the
            error names its rows.
    """
    geometry = rows.geometry
    missing = geometry.isna()
    if missing.any():
        raise VectorValidationError.at_rows(
            rows,
            missing,
            "geometry is missing",
            fix="Supply a geometry or remove the rows.",
        )
    empty = geometry.is_empty
    if empty.any():
        raise VectorValidationError.at_rows(
            rows,
            empty,
            "geometry is empty",
            fix="Supply a nonempty geometry or remove the rows.",
        )
    invalid = ~geometry.is_valid
    if invalid.any():
        reason = explain_validity(geometry.loc[invalid].iloc[0])
        raise VectorValidationError.at_rows(
            rows,
            invalid,
            f"geometry is invalid ({reason})",
            fix="Repair it, for example with rows.make_valid(), before this operation.",
        )


def dated(rows: gpd.GeoDataFrame) -> None:
    """Require each row's time stated whole: a datetime, or an ordered start/end period containing it.

    Undated rows pass; they are timeless.

    Raises:
        VectorValidationError: A time does not parse, a period states one
            bound, ends before it starts, or does not contain its datetime.
    """
    for column in (DATETIME, START_DATETIME, END_DATETIME):
        if column not in rows:
            continue
        unparseable = rows[column].notna() & parse_instants(rows[column]).isna()
        if unparseable.any():
            raise VectorValidationError.at_rows(
                rows,
                unparseable,
                f"{column} is not a datetime",
                fix="State it as an ISO 8601 string or a datetime.",
            )

    unstated = pd.Series(False, index=rows.index)
    stated_start = rows[START_DATETIME].notna() if START_DATETIME in rows else unstated
    stated_end = rows[END_DATETIME].notna() if END_DATETIME in rows else unstated
    half = stated_start != stated_end
    if half.any():
        raise VectorValidationError.at_rows(
            rows,
            half,
            f"they state one of {START_DATETIME} and {END_DATETIME}",
            fix="State both bounds of the period, or neither.",
        )

    starts, ends = parse_timespans(rows)
    reversed_period = ends < starts
    if reversed_period.any():
        raise VectorValidationError.at_rows(
            rows,
            reversed_period,
            f"{END_DATETIME} precedes {START_DATETIME}",
            fix="Swap or correct the bounds.",
        )
    if DATETIME in rows:
        nominal = parse_instants(rows[DATETIME])
        outside = nominal.notna() & starts.notna() & ~nominal.between(starts, ends)
        if outside.any():
            raise VectorValidationError.at_rows(
                rows,
                outside,
                f"{DATETIME} lies outside {START_DATETIME}/{END_DATETIME}",
                fix="Move datetime into the period, or widen the period.",
            )


def wgs84_geometry(rows: gpd.GeoDataFrame) -> None:
    """Require geometry known to be WGS84: a WGS84 table, or STAC Item rows.

    A row taken from a table loses the table's CRS; STAC states Item
    geometry in WGS84, so only an Item row still knows its own.

    Raises:
        VectorValidationError: The rows state no WGS84 CRS and are not STAC
            Items.
    """
    if rows.crs is not None and CRS(rows.crs) == CRS("EPSG:4326"):
        return
    if any(column not in rows for column in ITEM_COLUMNS):
        raise VectorValidationError.at_rows(
            rows,
            pd.Series(True, index=rows.index),
            "geometry has no known CRS; a row loses its table's CRS, and only a "
            "STAC Item row states its own (WGS84)",
            fix="Select a one-row table, rows.iloc[[i]].gs, to keep the table's CRS.",
        )
