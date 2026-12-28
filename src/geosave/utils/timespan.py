"""The time an object covers.

Timespan.parse("2025-06")   2025-06-01 00:00 through 2025-06-30 23:59:59.999999
"""

from __future__ import annotations

import re
from calendar import monthrange
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, time, timezone

# ISO ("2025-06-07") or compact ("20250607") date, with an optional time of day.
_DATE_PATTERN = re.compile(
    r"(?P<year>\d{4})"
    r"(?:-?(?P<month>\d{2})"
    r"(?:-?(?P<day>\d{2})"
    r"(?P<time>[T ].+)?"
    r")?)?"
)

type SomeTimespan = Timespan | str | tuple[str | datetime, str | datetime]
"""Dates that `Timespan.parse` reads."""


@dataclass(frozen=True, slots=True)
class Timespan:
    """The whole time an object covers, both ends included, in UTC.

    A single moment has equal ends. Unpack the ends as `start, end = timespan`.

    Args:
        start: First covered moment. Without a timezone it is UTC.
        end: Last covered moment. Without a timezone it is UTC.

    Attributes:
        start: First covered moment, in UTC without a timezone, as xarray stores dates.
        end: Last covered moment, in UTC without a timezone.

    Raises:
        ValueError: The end precedes the start.

    Examples:
        >>> june = Timespan.parse("2025-06")
        >>> june == Timespan.parse("2025-06-01/2025-06-30")
        True
        >>> scene.sel(time=slice(*june))
    """

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        """Convert both ends to UTC and check their order."""
        for name in ("start", "end"):
            moment = getattr(self, name)
            if moment.tzinfo is not None:
                moment = moment.astimezone(timezone.utc).replace(tzinfo=None)
                object.__setattr__(self, name, moment)

        if self.end < self.start:
            raise ValueError(f"The end {self.end} precedes the start {self.start}.")

    def __iter__(self) -> Iterator[datetime]:
        """Yield the start, then the end."""
        yield self.start
        yield self.end

    @classmethod
    def parse(cls, value: SomeTimespan) -> Timespan:
        """Read dates as people write them.

        A year, month or day covers all of itself, as in pystac-client.
        Text with a time of day is that exact moment.

        Args:
            value: ISO or compact date, a `"start/end"` interval, or a pair of
                dates or datetimes.

        Returns:
            The covered time. An existing timespan is returned unchanged.

        Raises:
            ValueError: A date is invalid or the end precedes the start.

        Examples:
            >>> Timespan.parse("2025-06").end
            datetime.datetime(2025, 6, 30, 23, 59, 59, 999999)
            >>> Timespan.parse("2025-05/2025-06").start
            datetime.datetime(2025, 5, 1, 0, 0)
        """
        if isinstance(value, Timespan):
            return value

        if isinstance(value, str):
            first, _, last = value.partition("/")
            value = (first, last) if "/" in value else (value, value)

        start, end = value
        if isinstance(start, str):
            start, _ = _parse_date(start)
        if isinstance(end, str):
            _, end = _parse_date(end)
        return cls(start, end)


def _parse_date(text: str) -> tuple[datetime, datetime]:
    """Read the first and last moment one date covers."""
    match = _DATE_PATTERN.fullmatch(text)
    if match is None:
        raise ValueError(
            f"Unsupported date {text!r}. Write a year, month, day or timestamp, "
            "such as '2025-06' or '2025-06-07T10:30:15Z'."
        )

    if match["time"]:
        moment = datetime.fromisoformat(text)
        return moment, moment

    year = int(match["year"])
    first = datetime(year, int(match["month"] or 1), int(match["day"] or 1))

    last_month = int(match["month"] or 12)
    last_day = int(match["day"] or monthrange(year, last_month)[1])
    return first, datetime.combine(datetime(year, last_month, last_day), time.max)
