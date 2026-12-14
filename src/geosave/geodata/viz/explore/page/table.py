"""The explorer's attribute tables: one tab per vector layer, below the map."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from functools import partial
from typing import TYPE_CHECKING

import pandas as pd
import panel as pn
import param
from odc.geo.geom import BoundingBox

from ..layers.raster import RasterLayer
from ..layers.vector import VectorLayer
from ..subscriptions import unwatch_all

if TYPE_CHECKING:
    from ..explorer import Explorer


# The sidebar's type sizes. Headers keep their case: upper case turns "Mg"
# (megagrams) into "MG".
# Selectors carry the theme's own prefix, which its later stylesheet would
# otherwise win with.
TABLE_STYLESHEET = """
:host .pnx-tabulator.tabulator { font-size: 12px; }
:host .pnx-tabulator.tabulator .tabulator-header .tabulator-col .tabulator-col-title {
  font-size: 11px; font-weight: 600; text-transform: none !important;
}
:host .pnx-tabulator.tabulator .tabulator-header-filter input { font-size: 12px; }
:host .pnx-tabulator.tabulator .tabulator-footer .tabulator-page {
  font-size: 12px; padding: 2px 10px;
}
"""


class AttributeTable(pn.ui.Tabulator):
    """Browse records and own their selected footprints and opened rasters."""

    _rename = {
        **pn.ui.Tabulator._rename,
        "raster_rows": None,
        "rasters": None,
        "error": None,
    }

    raster_rows = param.List(default=[], item_type=int)
    rasters = param.Dict(default={})
    error = param.String(default="")

    def __init__(
        self, frame, *, name: str, explorer: Explorer, is_catalog: bool
    ) -> None:
        self._explorer = explorer
        self._load_generation = 0
        self._released = False
        # A table without a CRS has no place on the map; reading it raises.
        _ = frame.gs.crs
        self.is_catalog = is_catalog
        if is_catalog:
            frame.stac.validate()

        layer = VectorLayer(frame, name=name)
        self.footprints = layer
        self.source_frame = layer.source_frame

        frame = pd.DataFrame(self.source_frame[layer.columns])
        self._raster_column = "raster"
        while self._raster_column in frame.columns:
            self._raster_column += "_"
        formatters = {}
        titles = {}
        text_align = {}
        # Whole numbers are mostly identifiers, such as osm_id: no digit grouping.
        for column in frame.columns:
            if pd.api.types.is_integer_dtype(frame[column]):
                formatters[column] = {"type": "plaintext"}
                text_align[column] = "left"
        if self.is_catalog:
            frame.insert(0, self._raster_column, frame.index.isin(self.raster_rows))
            formatters[self._raster_column] = {"type": "tickCross"}
            titles[self._raster_column] = "Raster"
        super().__init__(
            frame,
            selectable="checkbox",
            formatters=formatters,
            titles=titles,
            text_align=text_align,
            header_tooltips={
                self._raster_column: "Show or hide this row's raster. The left checkbox controls its footprint."
            }
            if self.is_catalog
            else {},
            disabled=True,
            show_index=False,
            header_filters=True,
            pagination="local",
            page_size=8,
            row_height=30,
            height=280,
            layout="fit_data_stretch",
            sizing_mode="stretch_width",
            stylesheets=[TABLE_STYLESHEET],
        )
        self._subscriptions = [
            self.param.watch(self._select_footprints, "selection"),
            self.param.watch(self._show_filtered_rows, ["filters", "value"]),
            layer.param.watch(self._filter_period, "period"),
        ]
        self.on_click(self._zoom_to_row)
        if self.is_catalog:
            self.on_click(self._toggle_raster, column=self._raster_column)
            self._subscriptions.append(
                self.param.watch(self._tick_rasters, "raster_rows")
            )
        # A plain filter keeps the period subscription here. Panel's bound
        # filters install a watcher that remove_filter does not detach.
        self.add_filter(self._filter_dates)
        self._select_footprints()
        self._show_filtered_rows()

    def copy_from(self, source: AttributeTable) -> None:
        """Copy another table's presentation and selections without reopening assets."""
        self.footprints.param.update(
            name=source.footprints.name,
            color=source.footprints.color,
            alpha=source.footprints.alpha,
            visible=source.footprints.visible,
            period=source.footprints.period,
        )
        self.filters = deepcopy(source.filters)
        self.sorters = deepcopy(source.sorters)
        self.page_size = source.page_size
        self.page = source.page
        self.selection = list(source.selection)

        # Restore only completed loads, before their ticks can start another read.
        self.rasters = {
            position: raster.copy() for position, raster in source.rasters.items()
        }
        self.raster_rows = list(self.rasters)

    def _select_footprints(self, *_):
        self.footprints.footprint_rows = list(self.selection)

    def _zoom_to_row(self, event):
        """Frame the clicked row's feature; the raster tick only opens its raster."""
        if self._released or event.column == self._raster_column:
            return

        geometry = self.footprints.display_frame.geometry.iloc[event.row]
        if geometry is None or geometry.is_empty:
            return

        self._explorer.zoom(BoundingBox(*geometry.bounds, crs="EPSG:3857"))

    def _toggle_raster(self, event):
        if self._released:
            return
        rows = list(self.raster_rows)
        if event.row in rows:
            rows.remove(event.row)
        else:
            rows.append(int(event.row))
        self.raster_rows = rows

    def _tick_rasters(self, *_):
        # A failed load may have rolled back the ticks during event dispatch.
        ticked = self.value.index.isin(self.raster_rows)
        if not (self.value[self._raster_column].to_numpy(dtype=bool) == ticked).all():
            value = self.value.copy()
            value[self._raster_column] = ticked
            self.value = value

    def _filter_dates(self, frame):
        return self.footprints.filter_dates(frame, self.footprints.period)

    def _filter_period(self, *_):
        self.param.trigger("value")

    def _show_filtered_rows(self, *_):
        self.footprints.shown_rows = list(self.current_view.index)

    def open_row_raster(self, position: int) -> RasterLayer:
        """Open one catalog row lazily, titled by its collection and date."""
        import odc.stac

        from geosave.geodata.products.stac.load import load_dataset

        row = self.source_frame.iloc[position]
        title = str(row.get("collection") or row.get("id", position))
        date = row.get("datetime", row.get("start_datetime"))
        if pd.notna(date) and hasattr(date, "strftime"):
            title += f" · {date:%Y-%m-%d}"

        # Keep the finest detail and limit zoomed-in reads to nearby chunks.
        items = self.source_frame.iloc[[position]].stac.to_items()
        (parsed,) = odc.stac.parse_items(items)
        finest = parsed.geoboxes()[0]
        raster = load_dataset(
            items,
            geobox=finest,
            chunks={dim: 1024 for dim in finest.dimensions},
            stamps=["classification", "rgb"],
        )

        return RasterLayer(raster, name=title)

    @param.depends("raster_rows", watch=True)
    def open_checked_rows(self) -> None:
        """Open the rasters of newly checked rows, and drop the unchecked rows'."""
        self._load_generation += 1
        generation = self._load_generation
        checked_rows = list(self.raster_rows)
        new_rows = []
        for position in checked_rows:
            if position not in self.rasters:
                new_rows.append(position)
        if not new_rows:
            self._keep_rasters(checked_rows, {})
            return
        # Metadata reads can wait on remote files; a running page stays live.
        pn.state.execute(
            partial(self._open_new_rows, checked_rows, new_rows, generation)
        )

    async def _open_new_rows(
        self, checked_rows: list[int], new_rows: list[int], generation: int
    ) -> None:
        if generation != self._load_generation:
            return
        try:
            rasters_by_row = await asyncio.to_thread(self._open_rows, new_rows)
        except (OSError, ValueError, KeyError, TypeError, NotImplementedError) as error:
            if generation != self._load_generation:
                return
            # Preserve already open rows when this request fails.
            self.error = str(error)
            self.raster_rows = sorted(self.rasters)
            return
        # A later check superseded this one while its rows opened.
        if generation != self._load_generation:
            return
        self.error = ""
        self._keep_rasters(checked_rows, rasters_by_row)

    def cancel_loads(self) -> None:
        """Invalidate pending reads and keep only successfully opened rows checked."""
        self._load_generation += 1
        self.raster_rows = list(self.rasters)

    def _open_rows(self, positions: list[int]) -> dict[int, RasterLayer]:
        rasters_by_row = {}
        for position in positions:
            rasters_by_row[position] = self.open_row_raster(position)
        return rasters_by_row

    def _keep_rasters(
        self, checked_rows: list[int], rasters_by_row: dict[int, RasterLayer]
    ) -> None:
        # The checked rows' rasters already open, then the newly opened ones.
        rasters = {}
        for position, raster in self.rasters.items():
            if position in checked_rows:
                rasters[position] = raster
        rasters.update(rasters_by_row)
        if rasters.keys() != self.rasters.keys():
            self.rasters = rasters

    def uncheck_row_of(self, raster: RasterLayer) -> None:
        """Uncheck the row that opened `raster`, closing its raster."""
        for position, opened_raster in self.rasters.items():
            if opened_raster is raster:
                remaining = []
                for row in self.raster_rows:
                    if row != position:
                        remaining.append(row)
                self.raster_rows = remaining
                return

    def release(self) -> None:
        """Detach this table from its layer; later clicks have no effect."""
        self._released = True
        self._load_generation += 1

        unwatch_all(self._subscriptions)


def create_table_view(table: AttributeTable) -> pn.ui.Column:
    """Return a table under its date filter, when its rows have dates."""
    controls = []
    if table.footprints.period is not None:
        controls.append(
            pn.ui.DateRangePicker.from_param(
                table.footprints.param.period, size="small", width=300
            )
        )
    controls.append(table)

    return pn.ui.Column(*controls, sizing_mode="stretch_width")
