"""Read observation instants and periods from vector rows."""

from __future__ import annotations

import pandas as pd

from geosave.errors import VectorValidationError
from geosave.geodata.conventions import DATETIME, END_DATETIME, START_DATETIME
from geosave.utils.datetime import INSTANT_DTYPE, parse_instants


def parse_timespans(
    rows: pd.DataFrame, *, strict: bool = False
) -> tuple[pd.Series, pd.Series]:
    """Parse each row's STAC time columns into its first and last instant.

    A row states `datetime` or a `start_datetime`/`end_datetime` period.
    A missing bound falls back to `datetime`. An undated row has NaT in both.

    Args:
        rows: Vector rows with any of the STAC time columns.
        strict: Validate supplied dates and periods before filling missing
            bounds. By default, unparseable values count as missing.

    Returns:
        First instants and last instants, naive UTC, indexed as `rows`.

    Raises:
        VectorValidationError: In strict mode, a date is invalid, a period
            is incomplete or reversed, or its datetime lies outside it.

    Examples:
        >>> starts, ends = parse_timespans(catalog)
        >>> starts.dt.strftime("%Y-%m-%d").tolist()
        ['2024-03-08', '2024-03-28']
    """
    instants = {}
    for column in (DATETIME, START_DATETIME, END_DATETIME):
        if column not in rows:
            continue
        values = rows.loc[:, column]
        instants[column] = parse_instants(values)
        if strict:
            unparseable = values.notna() & instants[column].isna()
            if unparseable.any():
                raise VectorValidationError.at_rows(
                    rows,
                    unparseable,
                    f"{column} is not a datetime",
                    fix="State it as an ISO 8601 string or a datetime.",
                )

    undated = pd.Series(pd.NaT, index=rows.index, dtype=INSTANT_DTYPE)
    nominal = instants.get(DATETIME, undated)
    starts = instants.get(START_DATETIME, undated)
    ends = instants.get(END_DATETIME, undated)

    if strict:
        missing_bound = starts.isna() != ends.isna()
        if missing_bound.any():
            raise VectorValidationError.at_rows(
                rows,
                missing_bound,
                f"they state one of {START_DATETIME} and {END_DATETIME}",
                fix="State both bounds of the period, or neither.",
            )

        reversed_period = ends < starts
        if reversed_period.any():
            raise VectorValidationError.at_rows(
                rows,
                reversed_period,
                f"{END_DATETIME} precedes {START_DATETIME}",
                fix="Swap or correct the bounds.",
            )

        outside = nominal.notna() & starts.notna() & ~nominal.between(starts, ends)
        if outside.any():
            raise VectorValidationError.at_rows(
                rows,
                outside,
                f"{DATETIME} lies outside {START_DATETIME}/{END_DATETIME}",
                fix="Move datetime into the period, or widen the period.",
            )

    return starts.fillna(nominal), ends.fillna(nominal)
