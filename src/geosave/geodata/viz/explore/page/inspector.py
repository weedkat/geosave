"""Read-only details for a displayed layer or an original catalog Item."""

from __future__ import annotations

import json
from html import escape
from math import hypot
from typing import TYPE_CHECKING

import panel as pn
from odc.geo import CRS
from panel.viewable import Viewer
from pyproj.exceptions import CRSError

from geosave.geodata.vector.utils.time import parse_timespans

from ..layers.group import RasterGroup
from ..layers.vector import VectorLayer
from ..subscriptions import unwatch_all
from .legend import format_legend
from .theme import MATERIAL_STYLESHEET

if TYPE_CHECKING:
    from ..explorer import Explorer
    from ..layers.layer import Layer
    from .table import AttributeTable


INSPECTOR_STYLE = """
h2 { font-size: 15px; margin: 0; overflow-wrap: anywhere; }
h3 {
  font-size: 12px; margin: 0 0 10px; overflow-wrap: anywhere;
}
dl { margin: 0; overflow-wrap: anywhere; }
dt { font-size: 11px; color: var(--mui-palette-text-secondary); }
dd { margin: 0 0 8px; }
summary { cursor: pointer; padding: 3px 0; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; max-height: 280px; overflow: auto; }
"""


def format_info(values: dict) -> str:
    """Show scalar fields first and fold detailed source declarations."""
    fields, declarations = [], []
    for key, value in values.items():
        label = escape(str(key))
        if isinstance(value, dict | list | tuple):
            text = escape(json.dumps(value, indent=2, default=str))
            declarations.append(
                f"<details><summary>{label}</summary><pre>{text}</pre></details>"
            )
        elif value is not None:
            fields.append(f"<dt>{label}</dt><dd>{escape(str(value))}</dd>")
    return "<dl>" + "".join(fields) + "</dl>" + "".join(declarations)


def asset_details(asset: dict, item) -> dict:
    """Describe the native asset, keeping URLs and their credentials private."""
    fields = {}
    code = asset.get("proj:code", item.get("proj:code"))
    epsg = asset.get("proj:epsg", item.get("proj:epsg"))
    if isinstance(code, str):
        fields["CRS"] = code
    elif isinstance(epsg, int):
        fields["CRS"] = f"EPSG:{epsg}"
    shape = asset.get("proj:shape", item.get("proj:shape"))
    if isinstance(shape, list) and len(shape) == 2:
        fields["Native grid"] = f"{shape[1]} × {shape[0]} pixels"
    affine = asset.get("proj:transform", item.get("proj:transform"))
    if isinstance(affine, list) and len(affine) >= 6 and "CRS" in fields:
        try:
            unit = CRS(fields["CRS"]).units[0]
        except CRSError:
            pass  # An unrecognised CRS can still be inspected as declared.
        else:
            a, b, _, d, e, _ = affine[:6]
            unit = "m" if unit == "metre" else unit
            fields["Pixel size"] = f"{hypot(a, d):g} × {hypot(b, e):g} {unit}"
    bands = asset.get("raster:bands")
    if bands and len(bands) == 1:
        band = bands[0]
        fields["Data type"] = band.get("data_type")
        fields["Unit"] = band.get("unit")
        fields["No data"] = band.get("nodata")
    for key, value in asset.items():
        if key.startswith(
            ("raster:", "eo:", "classification:", "proj:")
        ) and key not in ("proj:shape", "proj:epsg", "proj:code"):
            fields[key] = value
    return fields


def item_details(
    table: AttributeTable, row: int, layer: Layer | None
) -> tuple[str, str]:
    """Read the declared native grid and acquisition without opening any asset."""
    source = table.source_frame
    item = source.iloc[row]
    starts, ends = parse_timespans(source.iloc[[row]])
    start, end = starts.iloc[0], ends.iloc[0]
    acquired = str(start) if start == end else f"{start} – {end}"
    status = "Outside the workspace"
    if isinstance(layer, RasterGroup):
        if row in layer.excluded:
            status = "Excluded"
        elif row in layer.observation.rows:
            status = "In the selected interval"
        else:
            status = "Outside the selected interval"
    elif layer is not None:
        status = "Loaded"
    details = {
        "Acquisition (UTC)": acquired,
        "Catalog": table.label,
        "Group": layer.name if layer is not None else "—",
        "Status": status,
    }
    if "collection" in item and isinstance(item.collection, str):
        details["Collection"] = item.collection
    if "pass_id" in item:
        details["Pass"] = item.pass_id

    output = []
    for name, asset in item["assets"].items():
        if not asset:
            continue
        output.append(f"<h3>Asset · {escape(name)}</h3>")
        output.append(format_info(asset_details(asset, item)))
    return format_info(details), "".join(output)


def feature_details(layer: VectorLayer, row: int) -> tuple[str, str]:
    """Keep geometry and display status separate from the source attributes."""
    feature = layer.source_frame.iloc[row]
    geometry = layer.source_frame.geometry.iloc[row]
    if row not in layer.footprint_rows:
        status = "Unchecked"
    elif row not in layer.shown_rows:
        status = "Filtered out"
    else:
        status = "Shown" if layer.visible else "Layer hidden"
    fields = {
        "Layer": layer.name,
        "Geometry": geometry.geom_type if geometry is not None else "Empty",
        "CRS": layer.source_frame.crs.to_string(),
        "Status": status,
    }
    attributes = {key: feature[key] for key in layer.columns}
    return format_info(fields), format_info(attributes) or "<p>No attributes</p>"


def layer_details(layer: Layer) -> str:
    """Separate the current interval from the grid shared by a whole group."""
    output = []
    if isinstance(layer, RasterGroup):
        date = layer.date_labels[layer.times.index(layer.time)]
        sources = [
            str(layer.sources.at[row, "id"])
            for row in layer.observation.rows
            if row not in layer.excluded
        ]
        output.append(
            format_info(
                {
                    "Interval (UTC)": date,
                    "Included Items": ", ".join(sources) or "None",
                }
            )
        )
    output.append(format_info(layer.get_info()))
    return "".join(output)


def info_pane() -> pn.ui.HTML:
    """Use the page's typography and colours for read-only metadata."""
    return pn.ui.HTML(
        "",
        margin=0,
        sizing_mode="stretch_width",
        stylesheets=[MATERIAL_STYLESHEET, INSPECTOR_STYLE],
    )


class Inspector(Viewer):
    """Follow inspection independently of the layer that controls the map."""

    def __init__(self, explorer: Explorer):
        super().__init__()
        self._explorer = explorer
        self._links = []
        self._title = info_pane()
        self._back = pn.ui.Button(
            label="Back",
            icon="arrow_back",
            variant="text",
            size="small",
            margin=0,
            on_click=lambda _: explorer.param.update(inspected_row=None),
        )
        self.tabs = pn.ui.TabMenu(items=["Info", "Legend"], active=0, margin=0)
        self.info = info_pane()
        self.detail = info_pane()
        self._view = pn.ui.Column(
            pn.ui.Row(
                self._title,
                self._back,
                margin=(12, 0, 4, 0),
                sizing_mode="stretch_width",
            ),
            self.tabs,
            pn.ui.Column(
                self.info, self.detail, margin=(12, 0), sizing_mode="stretch_width"
            ),
            margin=(0, 16),
            sizing_mode="stretch_width",
        )
        self._subscriptions = [
            self.tabs.param.watch(self._switch, "active"),
            explorer.param.watch(
                self._follow, ["layers", "active_layer", "inspected_row"]
            ),
        ]
        self._follow()

    def __panel__(self):
        return self._view

    def open_on_inspection(self, page: pn.ui.Page) -> None:
        """Open the drawer on an explicit row click, including repeated clicks."""

        def reveal(event):
            if event.new is not None:
                page.contextbar_open = True

        self._subscriptions.append(self._explorer.param.watch(reveal, "inspected_row"))

    def _switch(self, *_):
        self.info.visible = self.tabs.active == 0
        self.detail.visible = self.tabs.active == 1

    def _follow(self, *events):
        unwatch_all(self._links)
        viewer = self._explorer
        target = viewer.inspected_row
        self._back.visible = target is not None
        self.tabs.visible = target is not None or viewer.active_layer is not None
        if not self.tabs.visible:
            self._title.object = "<p>Select a layer or a table row.</p>"
            self.info.object = self.detail.object = ""
            return

        if target is None:
            layer = viewer.active_layer
            section = "Legend"
        else:
            label, row = target
            table = viewer.tables[label]
            if table.catalog is None:
                layer = table.footprints
                section = "Attributes"
            else:
                layer = next(
                    (g.layer for g in table.catalog.groups.values() if row in g.rows),
                    None,
                )
                section = "Assets"
        if any(event.name == "inspected_row" for event in events):
            self.tabs.active = 0
        self.tabs.items = ["Info", section]
        self._switch()

        def refresh(*_):
            if target is None:
                assert layer is not None
                name = layer.name
                self.info.object = layer_details(layer)
                self.detail.object = format_legend(layer)
            else:
                label, row = target
                if isinstance(layer, VectorLayer):
                    name = layer.feature_name(row)
                    self.info.object, self.detail.object = feature_details(layer, row)
                else:
                    table = viewer.tables[label]
                    name = str(table.source_frame.at[row, "id"])
                    self.info.object, self.detail.object = item_details(
                        table, row, layer
                    )
            self._title.object = f"<h2>{escape(name)}</h2>"

        if layer is not None:
            fields = {"name", *layer.legend_params}
            if isinstance(layer, RasterGroup):
                fields.update(["time", "freq", "method", "excluded"])
            elif isinstance(layer, VectorLayer):
                fields.update(["shown_rows", "footprint_rows", "visible"])
            self._links.append(layer.param.watch(refresh, sorted(fields)))
        refresh()

    def release(self) -> None:
        """Disconnect the inspected layer and page when their session ends."""
        unwatch_all(self._links)
        unwatch_all(self._subscriptions)
