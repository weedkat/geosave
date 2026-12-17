"""The Explorer's selectable attribute tables and column filters."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

import pandas as pd
import panel as pn
from odc.geo.geom import BoundingBox

from geosave.geodata.vector.utils.time import parse_instants

from ..catalog import Catalog
from ..layers.vector import VectorLayer, table_columns
from ..mercator import to_web_mercator
from ..subscriptions import unwatch_all

if TYPE_CHECKING:
    from ..explorer import Explorer


TABLE_STYLESHEET = """
:host .pnx-tabulator.tabulator { font-size: 12px; }
/* Tabulator measures these heights once, including the filter inputs.
   Size the row from its visible contents so hiding them leaves no gap. */
:host .tabulator-headers,
:host .tabulator-headers > * { height: auto !important; }
:host .tabulator .tabulator-header .tabulator-header-contents .tabulator-headers {
  display: inline-flex;
}
:host(.hide-filters) .tabulator-header-filter { display: none; }
/* Limit the rows only. Headers and pagination take their natural height. */
:host .pnx-tabulator.tabulator .tabulator-tableholder {
  height: auto !important;
  max-height: var(--geosave-table-height, 7rem);
}
:host .pnx-tabulator.tabulator .tabulator-header .tabulator-col .tabulator-col-content {
  padding: 6px 10px;
}
/* Preserve the case of identifiers and units, e.g. Mg. */
:host .tabulator-col-title { text-transform: none !important; }
"""


ID_LINKS = """
:host .pnx-tabulator .tabulator-row .tabulator-cell[tabulator-field="id"] {
  color: var(--mui-palette-primary-main);
  cursor: pointer;
}
:host .pnx-tabulator .tabulator-cell[tabulator-field="id"]:hover {
  text-decoration: underline;
}
"""

CATALOG_TITLES = {
    "datetime": "Acquired (UTC)",
    "start_datetime": "Start (UTC)",
    "end_datetime": "End (UTC)",
    "id": "Item ID",
    "collection": "Collection",
}


class AttributeTable(pn.ui.Tabulator):
    """Browse records and forward check changes to the catalog or vector layer."""

    def __init__(
        self, frame, *, name: str, explorer: Explorer, is_catalog: bool
    ) -> None:
        self._explorer = explorer
        self._released = False
        # A table without a CRS has no place on the map; reading it raises.
        _ = frame.gs.crs
        self.catalog: Catalog | None = None
        self.footprints = None
        self.metadata_columns = []

        if is_catalog:
            frame.stac.validate()
            self.source_frame = frame.reset_index(drop=True)
            self.catalog = Catalog(self.source_frame, name)
            self.bbox = to_web_mercator(
                BoundingBox(*frame.total_bounds, crs=frame.crs).polygon
            )
            columns = [
                key
                for key in CATALOG_TITLES
                if key in frame and frame[key].notna().any()
            ]
            for key in table_columns(self.source_frame):
                if key not in CATALOG_TITLES:
                    columns.append(key)
            self.metadata_columns = [
                key for key in ("stac_version", "type") if key in columns
            ]
        else:
            self.footprints = VectorLayer(frame, name=name)
            self.source_frame = self.footprints.source_frame
            self.bbox = self.footprints.bbox
            columns = self.footprints.columns

        frame = pd.DataFrame(self.source_frame[columns])
        if is_catalog:
            # Arrow timestamps are not recognized by Tabulator's date formatter.
            for key in ("datetime", "start_datetime", "end_datetime"):
                if key in frame:
                    frame[key] = (
                        parse_instants(self.source_frame[key])
                        .astype("string")
                        .fillna("")
                    )

        formatters = {}
        text_align = {}
        # Whole numbers are mostly identifiers, such as osm_id: no digit grouping.
        for column in frame.columns:
            if pd.api.types.is_integer_dtype(frame[column]):
                formatters[column] = {"type": "plaintext"}
                text_align[column] = "left"

        # Tabulator initializes header inputs from configuration. Without this
        # initial state its first browser update clears a served copy's filters.
        self._initial_filters: list[dict] = []
        super().__init__(
            frame,
            label=name,
            selectable="checkbox",
            formatters=formatters,
            hidden_columns=self.metadata_columns,
            header_filters=True,
            titles=CATALOG_TITLES if is_catalog else {},
            text_align=text_align,
            disabled=True,
            show_index=False,
            pagination="local" if len(frame) > 8 else None,
            page_size=8,
            row_height=30,
            configuration={
                "columnDefaults": {"titleFormatterParams": {"rowRange": "active"}},
                "initialHeaderFilter": self._initial_filters,
            },
            margin=0,
            layout="fit_columns",
            sizing_mode="stretch_width",
            stylesheets=[TABLE_STYLESHEET, ID_LINKS]
            if "id" in columns
            else [TABLE_STYLESHEET],
        )

        self.on_click(self._click_row)
        self._replacing_checks = False
        self._subscriptions = [self.param.watch(self._check_rows, "selection")]
        if self.catalog is not None:
            self._subscriptions.append(
                self.catalog.param.watch(self._restore_checks, "error")
            )
        else:
            assert self.footprints is not None
            self.footprints.footprint_rows = []
            self._subscriptions.append(
                self.param.watch(self._show_filtered_rows, ["filters", "value"])
            )
            self._show_filtered_rows()

    @property
    def is_catalog(self) -> bool:
        """Whether checked rows load rasters."""
        return self.catalog is not None

    def copy_from(self, source: AttributeTable) -> None:
        """Copy another table's presentation and selections without reopening assets."""
        if self.footprints is not None and source.footprints is not None:
            self.footprints.param.update(
                name=source.footprints.name,
                color=source.footprints.color,
                alpha=source.footprints.alpha,
                visible=source.footprints.visible,
            )
        self.hidden_columns = list(source.hidden_columns)
        self.filters = deepcopy(source.filters)
        self.sorters = deepcopy(source.sorters)
        self.page_size = source.page_size
        self.page = source.page

        if self.catalog is not None and source.catalog is not None:
            self.catalog.copy_from(source.catalog)
            self.replace_checks(list(self.catalog.rows))
        else:
            self.replace_checks(list(source.selection))

    def replace_checks(self, rows: list[int]) -> None:
        """Replace the complete selection, including rows hidden by filters."""
        self._replacing_checks = True
        try:
            self.selection = rows
        finally:
            self._replacing_checks = False

    def _restore_checks(self, event):
        if event.new:
            self.replace_checks(list(event.obj.rows))

    def _check_rows(self, event):
        # A header click applies to the visible rows only. Tabulator sends a
        # global clear whenever any rows are checked, even if all are hidden.
        if self.filters and not self._replacing_checks:
            visible = self.current_view.index
            checked = set(event.new)
            hidden = [
                row for row in event.old if row not in visible and row not in checked
            ]
            if hidden and not event.new and len(hidden) == len(event.old):
                self.replace_checks([*hidden, *visible])
                return
            if hidden:
                self.replace_checks([*hidden, *event.new])
                return
        if self.catalog is not None:
            self.catalog.open_rows(event.new)
        else:
            assert self.footprints is not None
            self.footprints.footprint_rows = list(event.new)

    def _click_row(self, event):
        """Inspect an ID or frame another cell without changing checks."""
        if self._released:
            return

        if event.column == "id":
            self._explorer.inspect_row(self.label, event.row)
            return
        self.zoom_to_row(event.row)

    def zoom_to_row(self, position: int) -> None:
        """Frame a source row without changing its visibility or inspection.

        Args:
            position: Row position in the original table.
        """
        geometry = self.source_frame.geometry.iloc[position]
        if geometry is None or geometry.is_empty:
            return

        bounds = BoundingBox(*geometry.bounds, crs=self.source_frame.crs)
        self._explorer.zoom(bounds.to_crs("EPSG:3857"))

    def _show_filtered_rows(self, *_):
        assert self.footprints is not None
        self.footprints.shown_rows = list(self.current_view.index)

    def toolbar_controls(self) -> list[pn.ui.Checkbox]:
        """Show or hide the native header inputs, preserving each column's filter."""
        self._initial_filters[:] = self.filters
        filters = pn.ui.Checkbox(
            label=pn.bind(
                lambda items: f"Filters ({len(items)})" if items else "Filters",
                self.param.filters,
            ),
            value=bool(self.filters),
            disabled=self.value.columns.empty,
            align="center",
            size="small",
            margin=0,
        )
        self.param.update(
            css_classes=pn.bind(
                lambda visible: [] if visible else ["hide-filters"], filters.param.value
            )
        )
        controls = [filters]

        if self.is_catalog:
            show_metadata = pn.ui.Checkbox(
                label="STAC metadata",
                value=bool(self.metadata_columns)
                and set(self.metadata_columns).isdisjoint(self.hidden_columns),
                disabled=not self.metadata_columns,
                align="center",
                size="small",
                margin=0,
            )

            def toggle_metadata(event):
                hidden = [
                    key
                    for key in self.hidden_columns
                    if key not in self.metadata_columns
                ]
                self.hidden_columns = (
                    hidden if event.new else [*hidden, *self.metadata_columns]
                )

            show_metadata.param.watch(toggle_metadata, "value")
            controls.append(show_metadata)

        return controls

    def release(self) -> None:
        """Detach this table from its layer; later clicks have no effect."""
        self._released = True
        if self.catalog is not None:
            self.catalog.release()

        unwatch_all(self._subscriptions)
