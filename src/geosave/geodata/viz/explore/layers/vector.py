"""Draw checked features from one vector table in a shared style."""

from __future__ import annotations

from typing import Any, cast

import datashader as ds
import geoviews as gv
import holoviews as hv
import pandas as pd
import param
from holoviews.operation.datashader import datashade
from matplotlib.colors import to_hex
from odc.geo.geom import BoundingBox

from geosave.geodata.viz.geometry import split_by_geometry_type

from ..mercator import is_known_range, to_web_mercator
from .layer import Layer

# Colour of a vector given none.
FEATURE_COLOR = "#1f77b4"

# Element drawing each geometry type.
ELEMENTS: dict[str, type[hv.Element]] = {
    "Polygon": gv.Polygons,
    "LineString": gv.Path,
    "Point": gv.Points,
}

# Above each feature count Datashader aggregates that geometry type into an image.
RASTERIZATION_THRESHOLDS = {"Point": 50_000, "LineString": 5_000, "Polygon": 5_000}

# Columns hover shows, the first of the shown columns.
HOVER_COLUMNS = 4


def table_columns(frame) -> list[str]:
    """Return the columns a table and hover show: numbers, dates and text."""
    columns = []
    for key in frame.columns:
        if key == frame.geometry.name:
            continue
        values = frame[key]
        # Python's all(), since an empty pyarrow timestamp column has no `all` reduction.
        holds_text = all(isinstance(value, str) for value in values.dropna())
        if (
            pd.api.types.is_numeric_dtype(values)
            or pd.api.types.is_datetime64_any_dtype(values)
            or holds_text
        ):
            columns.append(str(key))
    return columns


class VectorLayer(Layer):
    """One vector on the map: its features in one colour, their attributes on hover.

    Row positions select the features drawn. Tables and raster loading
    belong to the Explorer.
    """

    icon = "polyline"

    draw_params = (*Layer.draw_params, "color", "shown_rows", "footprint_rows")
    legend_params = ("name", "color")
    summary_params = (*Layer.summary_params, "shown_rows", "footprint_rows")

    alpha = param.Number(0.3, bounds=(0.0, 1.0), label="Opacity")
    color = param.Color(FEATURE_COLOR, label="Color")
    shown_rows = param.List(default=[], item_type=int)
    footprint_rows = param.List(default=[], item_type=int)

    def __init__(self, frame, *, name=None, color=FEATURE_COLOR, alpha=0.3):
        """Show a frame's features in one colour.

        Args:
            frame: Features with a CRS.
            name: Name in the layer list. None names it "vector".
            color: Colour of the features.
            alpha: Opacity of polygon fills, lines and points.

        Raises:
            ValueError: The frame has no CRS, holds no geometry, or holds a
                GeometryCollection.
        """
        # 1. The rows, in the map's Web Mercator, by geometry type
        if frame.crs is None:
            raise ValueError("a map needs a CRS; use set_crs first")

        self.source_frame = frame.reset_index(drop=True)
        self.columns = table_columns(self.source_frame)

        # The map's extent of these features, in Web Mercator metres.
        self.bbox = to_web_mercator(
            BoundingBox(
                *self.source_frame.total_bounds, crs=self.source_frame.crs
            ).polygon
        )
        self.display_frame = self.source_frame.to_crs(3857)

        # Hover shows dates as text. The table keeps the native datetimes.
        for key in self.columns:
            if pd.api.types.is_datetime64_any_dtype(self.display_frame[key]):
                self.display_frame[key] = (
                    self.display_frame[key]
                    .dt.strftime("%Y-%m-%d %H:%M:%S %z")
                    .str.strip()
                )

        # Rows by geometry type, split once since filters only pick rows.
        self._groups = split_by_geometry_type(self.display_frame)
        super().__init__(
            name=name or "vector",
            color=to_hex(color),
            alpha=alpha,
            footprint_rows=list(range(len(self.source_frame))),
        )

        # 2. Every row shown until a table filters it
        self.shown_rows = list(range(len(self.source_frame)))
        # The last drawn element, and the settings and view it was drawn for.
        self._drawn_element = None
        self._drawn_settings = None

    def feature_name(self, position: int) -> str:
        """Name a feature consistently in the workspace and polygon picker."""
        row = self.source_frame.iloc[position]
        for key in ("name", "NAME", "district", "label", "id", *self.columns):
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                return value
        return f"Feature {position + 1}"

    @property
    def summary(self) -> str:
        """Return the feature count."""
        total = len(self.source_frame)
        visible = len(set(self.shown_rows).intersection(self.footprint_rows))
        if visible != total:
            return f"{visible:,} of {total:,} shown"
        return "1 feature" if total == 1 else f"{total:,} features"

    @property
    def swatches(self) -> dict[str, str]:
        """Return the layer's colour by its name."""
        return {self.name: self.color}

    def _create_copy(self):
        return type(self)(self.source_frame, name=self.name)

    @property
    def uses_datashader(self) -> bool:
        """Return whether Datashader draws any geometry type in this layer."""
        for kind, group in self._groups.items():
            if len(group) > RASTERIZATION_THRESHOLDS[kind]:
                return True

        return False

    def draw(self, view):
        """Return the shown features, drawn again only when a setting or a dense view changes."""
        x_range = y_range = None
        if view is not None:
            bounds = view.boundingbox
            x_range, y_range = (bounds.left, bounds.right), (bounds.bottom, bounds.top)
        # Glyphs draw the same at any viewport; only images of dense features resample.
        view = (x_range, y_range) if self.uses_datashader else None
        settings = ({name: getattr(self, name) for name in self.draw_params}, view)
        if self._drawn_element is None or settings != self._drawn_settings:
            self._drawn_element = self.render(x_range, y_range)
            self._drawn_settings = settings
        return self._drawn_element

    def render(self, x_range=None, y_range=None):
        """Draw the shown features as GeoViews elements, one per geometry type.

        Every geometry type of the layer gets its element whether or not any
        of its rows is shown, so the map's glyphs stay the same: showing rows
        changes a glyph's data, never adds one, which a notebook may not draw.
        """
        shown_index = pd.Index(self.shown_rows).intersection(self.footprint_rows)
        if not is_known_range(x_range) or not is_known_range(y_range):
            x_range = y_range = None

        elements = []
        for kind, rows in self._groups.items():
            group = rows.loc[rows.index.intersection(shown_index)]
            if group.empty:
                # GeoViews builds empty NumPy arrays from the hover columns'
                # dtypes. Only the empty glyph needs NumPy-compatible columns.
                group = group.astype(
                    {name: group[name].to_numpy().dtype for name in self.columns}
                )
            element = ELEMENTS[kind](
                group, vdims=self.columns, crs=gv.tile_sources.OSM.crs
            )
            if len(rows) > RASTERIZATION_THRESHOLDS[kind]:
                element = self._draw_dense_features(element, x_range, y_range)
            else:
                element = self._draw_features(kind, element)
            elements.append(element)

        return hv.Overlay(elements)

    def _draw_features(self, kind, element) -> hv.Element:
        """Draw features of one geometry type as glyphs in the layer's colour."""
        options: dict[str, Any] = {
            "color": self.color,
            "tools": ["hover"],
            "hover_tooltips": self.columns[:HOVER_COLUMNS],
            # Dynamic raster renderers can be appended after existing vectors.
            "backend_opts": {"glyph_renderer.level": "annotation"},
            "visible": self.visible,
        }

        # Polygons fill at the opacity and keep solid outlines, visible over a raster
        if kind == "Polygon":
            options["fill_alpha"] = self.alpha
            options["line_color"] = self.color
            options["line_alpha"] = 1
            options["line_width"] = 2
        else:
            options["alpha"] = self.alpha
            if kind == "Point":
                options["size"] = 7

        return cast("hv.Element", element.opts(**options, backend="bokeh"))

    def _draw_dense_features(self, element, x_range, y_range) -> hv.Element:
        """Draw many features of one geometry type as an image of where they lie."""
        shaded = datashade(
            element,
            aggregator=ds.count(),
            cmap=[self.color],
            min_alpha=255,
            dynamic=False,
            width=900,
            height=600,
            x_range=x_range,
            y_range=y_range,
        )

        return cast(
            "hv.Element",
            shaded.opts(
                visible=self.visible,
                alpha=self.alpha,
                backend_opts={"glyph_renderer.level": "annotation"},
                backend="bokeh",
            ),
        )

    def get_info(self):
        """Return feature count, CRS and source metadata."""
        return {
            "Rows": len(self.source_frame),
            "CRS": self.source_frame.crs.to_string(),
            "Geometry": self.source_frame.geom_type.value_counts().to_dict(),
            "Attributes": dict(self.source_frame.attrs),
        }
