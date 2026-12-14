"""The `stac` accessor of one row selected from an Item table."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from .rules import Rule
from .rules import catalog as catalog_rules
from .rules import vector as vector_rules

if TYPE_CHECKING:
    import pystac


class GeoItem:
    """Convert one STAC Item row of a catalog.

    The `gs` accessor checks the row as a one-row table, so a row and its
    catalog share the same rules for Item columns and assets.

    Examples:
        >>> row = catalog.iloc[0]
        >>> scene = stac.load_dataset([row.stac.to_item()], chunks={})
    """

    def __init__(self, row: pd.Series) -> None:
        """Bind the accessor to one row; `row.gs` refuses a Series without geometry."""
        self._row = row

    def validate(self, *rules: Rule) -> None:
        """Check the Item columns, then each rule in order.

        Args:
            *rules: Rules the operation adds.

        Raises:
            AttributeError: The Series is not a vector row.
            VectorValidationError: A rule is broken; the error names this row.
        """
        self._row.gs.validate(catalog_rules.item_columns, *rules)

    def to_item(self) -> pystac.Item:
        """Convert one WGS84 row to a native pystac Item.

        A row loses its table's CRS. For a projected catalog, use
        `catalog.iloc[[i]].stac.to_items()[0]` to reproject the geometry
        while the CRS is still known.

        Returns:
            The Item, with absolute asset hrefs and its Collection linked
            where the table defines it.

        Raises:
            VectorValidationError: The row lacks Item fields or absolute asset hrefs, or its
                coordinates fall outside longitude and latitude ranges.

        Examples:
            >>> catalog.iloc[0].stac.to_item().id
            '20250601T103000'
        """
        from geosave.geodata.stac.catalog.items import item_from_row

        self.validate(vector_rules.wgs84_geometry, catalog_rules.absolute_hrefs)
        return item_from_row(self._row)
