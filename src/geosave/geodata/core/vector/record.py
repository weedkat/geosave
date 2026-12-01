"""The `gs` accessor of one vector row: date and place one record."""

from __future__ import annotations

from typing import TYPE_CHECKING

import geopandas as gpd
import pandas as pd
from odc.geo.geom import Geometry
from shapely.geometry.base import BaseGeometry

from geosave.geodata.core.conventions import GEOMETRY

from .rules import Rule
from .rules.vector import dated, valid_geometry, wgs84_geometry
from .utils.time import parse_timespans

if TYPE_CHECKING:
    from geosave.geodata.core.region import GeoRegion
    from geosave.geodata.utils.datetime import DateRange


class GeoRecord:
    """Date and place one row of a GeoDataFrame.

    A row is checked as a one-row table, so it meets the same rules as its
    table. It keeps the table's columns but not its CRS: only a STAC Item
    row, WGS84 by STAC, knows where it lies. Select a one-row table,
    `rows.iloc[[i]].gs`, to keep another CRS.

    Raises:
        AttributeError: The Series has no `geometry` field.

    Examples:
        >>> row = catalog.iloc[0]
        >>> row.gs.timespan
        (Timestamp('2024-03-08 00:00:00'), Timestamp('2024-03-08 00:00:00'))
        >>> row.gs.region.locate()
        Place(...)
    """

    def __init__(self, row: pd.Series) -> None:
        """Bind the accessor to one row.

        Raises:
            AttributeError: The row has no geometry field.
        """
        # pandas registers `gs` on every Series; only a row with a geometry is a record.
        value = row.get(GEOMETRY)
        if GEOMETRY not in row.index or (
            value is not None and not isinstance(value, BaseGeometry)
        ):
            raise AttributeError(
                f"gs reads a vector row, which needs a {GEOMETRY!r} field. Select a "
                f"row of a GeoDataFrame whose geometry column is {GEOMETRY!r} "
                f"(rows.rename_geometry({GEOMETRY!r}))."
            )
        self._row = row

    def validate(self, *rules: Rule) -> None:
        """Require every rule of this row, as a one-row table.

        Args:
            *rules: Table rules, such as `valid_geometry` or `dated`.

        Raises:
            VectorValidationError: A rule is broken; the error names this row.

        Examples:
            >>> catalog.iloc[0].gs.validate(valid_geometry, dated)
        """
        table = self._to_table()
        for rule in rules:
            rule(table)

    def _to_table(self) -> gpd.GeoDataFrame:
        """Return this row as a one-row table, indexed by the row's label, without a CRS.

        pandas carries the table's attrs onto each of its rows, so the
        one-row table keeps them.
        """
        table = gpd.GeoDataFrame([self._row], geometry=GEOMETRY)
        table.attrs = self._row.attrs
        return table

    @property
    def timespan(self) -> DateRange | None:
        """Return the row's first and last instant, naive UTC, or None when undated.

        Raises:
            VectorValidationError: The row's time is incomplete or out of order.
        """
        self.validate(dated)
        starts, ends = parse_timespans(self._to_table())
        if pd.isna(starts.iloc[0]):
            return None
        return starts.iloc[0], ends.iloc[0]

    @property
    def region(self) -> GeoRegion:
        """Return the row's geometry and timespan, without opening assets.

        Raises:
            VectorValidationError: The geometry is broken or not known to be
                WGS84, or the row's time is incomplete or out of order.
        """
        from geosave.geodata.core.region import GeoRegion

        self.validate(valid_geometry, wgs84_geometry)
        geometry = Geometry(self._row[GEOMETRY], "EPSG:4326")
        return GeoRegion.from_geometry(geometry, timespan=self.timespan)
