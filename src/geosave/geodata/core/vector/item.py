"""The `stac` accessor of one row: convert one STAC Item row."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd
import shapely

from geosave.geodata.core.conventions import GEOMETRY

from .rules import Rule
from .rules.catalog import stac_items

if TYPE_CHECKING:
    import pystac

    from geosave.geodata.typing import Dataset


class GeoItem:
    """Convert one STAC Item row of a catalog.

    Every operation first requires `stac_items` of the row through `row.gs`,
    which checks it as a one-row table. The row is still a record: its `gs`
    accessor dates and places it.

    Examples:
        >>> row = catalog.iloc[0]
        >>> scene = stac.load_dataset([row.stac.to_item()], chunks={})
    """

    def __init__(self, row: pd.Series) -> None:
        """Bind the accessor to one row; `row.gs` refuses a Series without geometry."""
        self._row = row

    def validate(self, *rules: Rule) -> None:
        """Require a STAC Item row, then every rule.

        Args:
            *rules: Rules the operation adds.

        Raises:
            AttributeError: The Series is not a vector row.
            VectorValidationError: A rule is broken; the error names this row.
        """
        self._row.gs.validate(stac_items, *rules)

    def to_item(self) -> pystac.Item:
        """Convert this row to a native pystac Item, as `catalog.stac.to_items` does.

        Returns:
            The Item, with absolute asset hrefs and its Collection linked
            where the table defines it.

        Raises:
            VectorValidationError: The row is not a STAC Item row.

        Examples:
            >>> catalog.iloc[0].stac.to_item().id
            '20250601T103000'
        """
        from stac_geoparquet import to_dict

        from geosave.geodata.stac.catalog.items import build_item
        from geosave.geodata.stac.catalog.collections import read_collections

        self.validate()
        item_dict = to_dict(self._row.to_dict())
        # The table keeps no bbox column; the geometry states it.
        item_dict["bbox"] = shapely.bounds(self._row[GEOMETRY]).tolist()

        # pandas carries the table's attrs onto each of its rows.
        return build_item(item_dict, read_collections(self._row.attrs))

    def read_pixels(self, *args: Any, **kwargs: Any) -> Dataset:
        """Read the row's pixels onto a grid from the overview that fits it.

        The explorer's viewport reads need it. Load whole Items with
        `stac.load_dataset([row.stac.to_item()], ...)` instead.

        Raises:
            NotImplementedError: Always, until the overview-aware reader is rebuilt.
        """
        raise NotImplementedError(
            "read_pixels awaits the overview-aware reader; load whole Items "
            "with stac.load_dataset([row.stac.to_item()], ...)"
        )
