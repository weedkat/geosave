"""Parse exact instants as UTC. `Timespan` reads dates that cover a period."""

from __future__ import annotations

from datetime import datetime as dt

import numpy as np
import pandas as pd

INSTANT_DTYPE = "datetime64[us]"


def utc_timestamp(value: dt | np.datetime64 | str) -> pd.Timestamp:
    """Read a required instant as a timezone-aware UTC timestamp.

    Args:
        value: Datetime or ISO timestamp. Naive values are UTC.

    Raises:
        ValueError: The value is missing or invalid.

    Examples:
        >>> utc_timestamp("2025-06-01T10:00:00+02:00")
        Timestamp('2025-06-01 08:00:00+0000', tz='UTC')
    """
    # pandas also accepts integers such as 20250601 as calendar dates.
    if not isinstance(value, (dt, np.datetime64, str)):
        raise ValueError("Expected a datetime or ISO timestamp")

    instant = pd.to_datetime(value, format="ISO8601", utc=True)
    if not isinstance(instant, pd.Timestamp):
        raise ValueError("A timestamp is required")
    return instant


def parse_instants(values: pd.Series) -> pd.Series:
    """Parse a column of time values into naive UTC instants, NaT where unparseable."""
    instants = pd.to_datetime(values, format="mixed", utc=True, errors="coerce")
    return instants.dt.tz_convert(None).astype(INSTANT_DTYPE)
