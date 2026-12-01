"""Parse the STAC time columns of vector rows into instants.

Parsing never raises for invalid content: an unparseable value is NaT. The
`dated` rule rejects such rows before an operation relies on their time.
"""

from datetime import UTC
from datetime import datetime as DateTime

import pandas as pd

from geosave.geodata.core.conventions import DATETIME, END_DATETIME, START_DATETIME


# The time of an Item whose rasters state none. STAC dates every Item, so a
# timeless one, as an elevation model, spans all of time and so overlaps every
# window; `parse_timespans` reads it back as undated.
TIMELESS = (
    DateTime(1, 1, 1, tzinfo=UTC),
    DateTime(9999, 12, 31, 23, 59, 59, tzinfo=UTC),
)

# Microseconds hold TIMELESS, which lies past pandas' nanosecond range.
INSTANT_DTYPE = "datetime64[us]"


def parse_instant(value: object) -> pd.Timestamp:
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

    A row states `datetime`, or a `start_datetime`/`end_datetime` period; a
    missing bound falls back to `datetime`. An undated row, or one spanning
    TIMELESS, is NaT in both.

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
    nominal = parse_instants(rows[DATETIME]) if DATETIME in rows else undated
    starts = parse_instants(rows[START_DATETIME]) if START_DATETIME in rows else undated
    ends = parse_instants(rows[END_DATETIME]) if END_DATETIME in rows else undated
    starts = starts.fillna(nominal)
    ends = ends.fillna(nominal)

    first, last = (parse_instant(bound) for bound in TIMELESS)
    timeless = (starts == first) & (ends == last)
    return starts.mask(timeless), ends.mask(timeless)
