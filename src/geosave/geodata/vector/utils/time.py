"""Parse the STAC time columns of vector rows into instants.

Parsing never raises for invalid content: an unparseable value is NaT. The
`dated` rule rejects such rows before an operation relies on their time.
"""

from __future__ import annotations

from datetime import UTC, date

import numpy as np
import pandas as pd

from geosave.geodata.conventions import DATETIME, END_DATETIME, START_DATETIME

INSTANT_DTYPE = "datetime64[us]"


def parse_instant(
    value: date | np.datetime64 | str | None,
) -> pd.Timestamp | pd.api.typing.NaTType:
    """Parse one time value into a naive UTC instant.

    Args:
        value: A datetime, Timestamp or ISO string; naive values are UTC.

    Returns:
        The instant, or NaT for a missing or unparseable value.

    Examples:
        >>> parse_instant("2025-06-01T10:00:00+02:00")
        Timestamp('2025-06-01 08:00:00')
    """
    if value is None or value is pd.NA or value is pd.NaT:
        return pd.NaT

    try:
        instant = pd.Timestamp(value)
    except (ValueError, TypeError, OverflowError):
        return pd.NaT

    if instant.tzinfo is None:
        return instant
    return instant.tz_convert(UTC).tz_localize(None)


def parse_instants(values: pd.Series) -> pd.Series:
    """Parse a column of time values into naive UTC instants, NaT where unparseable."""
    return values.map(parse_instant).astype(INSTANT_DTYPE)


def parse_timespans(rows: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Parse each row's STAC time columns into its first and last instant.

    A row states `datetime` or a `start_datetime`/`end_datetime` period.
    A missing bound falls back to `datetime`. An undated row has NaT in both.

    Args:
        rows: Vector rows with any of the STAC time columns.

    Returns:
        First instants and last instants, naive UTC, indexed as `rows`.

    Examples:
        >>> starts, ends = parse_timespans(catalog)
        >>> starts.dt.strftime("%Y-%m-%d").tolist()
        ['2024-03-08', '2024-03-28']
    """
    undated = pd.Series(pd.NaT, index=rows.index, dtype=INSTANT_DTYPE)

    nominal = parse_instants(rows.loc[:, DATETIME]) if DATETIME in rows else undated
    starts = (
        parse_instants(rows.loc[:, START_DATETIME])
        if START_DATETIME in rows
        else undated
    )
    ends = (
        parse_instants(rows.loc[:, END_DATETIME]) if END_DATETIME in rows else undated
    )

    return starts.fillna(nominal), ends.fillna(nominal)
