"""Exceptions and warnings GeoSave raises, for callers that handle them separately.

Examples:
    >>> from geosave.errors import RasterValidationError

    >>> try:
    ...     scene.gs.validate()
    ... except RasterValidationError as error:
    ...     print(error)
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import TYPE_CHECKING, Self

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "CollectionNotFoundError",
    "GeoSaveWarning",
    "RasterValidationError",
    "UnreadMaskWarning",
    "VectorValidationError",
]


class CollectionNotFoundError(LookupError):
    """A STAC catalog does not publish the requested collection."""


class RasterValidationError(ValueError):
    """Explain invalid raster data without hiding unrelated programming errors.

    Args:
        message: Problem and suggested correction, understandable on its own.
        variable: DataArray or Dataset variable name, when known.
        path: Relative DataTree node path, when known.
        operation: Description of the operation that could not proceed.

    Examples:
        >>> error = RasterValidationError("No CRS. Assign the known CRS with raster.odc.assign_crs(...).", variable="red")
        >>> str(error)
        "Raster 'red': No CRS. Assign the known CRS with raster.odc.assign_crs(...)."
    """

    def __init__(
        self,
        message: str,
        *,
        variable: Hashable | None = None,
        path: str | None = None,
        operation: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.variable = variable
        self.path = path
        self.operation = operation

    def __str__(self) -> str:
        location = self.variable
        if self.path is not None and self.path != ".":
            location = self.path
            if self.variable is not None:
                location = f"{self.path}/{self.variable}"
        message = self.message
        if location is not None:
            message = f"Raster {location!r}: {message}"
        if self.operation is not None:
            message = f"{self.operation}. {message}"
        return message


class VectorValidationError(ValueError):
    """Explain invalid spatial records: which rows, what is wrong, how to fix it.

    Rules raise it through `missing_columns` or `at_rows`, so every message
    reads `<subject>: <problem>. <fix>`. Rows are named by index label, which
    a row accessor's one-row table keeps, so one message serves a table and
    a row.
    """

    # Rows named in one message; the rest are counted.
    NAMED_ROWS = 5

    @classmethod
    def missing_columns(cls, missing: Sequence[str], *, spec: str, fix: str) -> Self:
        """Name the columns a spec needs that the table or row lacks.

        Args:
            missing: Absent columns, in the order the spec lists them.
            spec: What needs them, such as "STAC Items".
            fix: How to obtain rows that have them.
        """
        return cls(f"Missing columns {list(missing)}, which {spec} need. {fix}")

    @classmethod
    def at_rows(
        cls, rows: pd.DataFrame, broken: pd.Series, problem: str, *, fix: str
    ) -> Self:
        """Name the rows that break a rule by index label, and by id when rows have one.

        Args:
            rows: The table the rule checked.
            broken: True for each offending row, in row order.
            problem: What is wrong with each of them.
            fix: How to correct them.
        """
        import numpy as np

        # Read by position: index labels may repeat, as after a concat.
        selected = np.asarray(broken, dtype=bool)
        labels = rows.index[selected].tolist()
        ids = rows["id"].to_numpy()[selected].tolist() if "id" in rows else None
        names = []
        for position in range(min(len(labels), cls.NAMED_ROWS)):
            name = repr(labels[position])
            if ids is not None:
                name += f" (id {ids[position]!r})"
            names.append(name)
        if len(labels) > cls.NAMED_ROWS:
            names.append(f"{len(labels) - cls.NAMED_ROWS} more")
        return cls(f"Rows {', '.join(names)}: {problem}. {fix}")


class GeoSaveWarning(UserWarning):
    """Base category for GeoSave warnings.

    Escalate the family with ``warnings.simplefilter("error", GeoSaveWarning)``.
    """


class UnreadMaskWarning(GeoSaveWarning):
    """A band's absence mask is not read."""
