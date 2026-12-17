"""A raster group is one styled, dated layer over its original catalog Items."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import geopandas as gpd
import geoviews as gv
import holoviews as hv
import numpy as np
import pandas as pd
import param
import xarray as xr
from odc.geo.geobox import GeoBox
from odc.geo.xr import rasterize

from .layer import Layer
from .observations import Observation, calendar_buckets, mosaic_observations
from .raster import RasterLayer


@dataclass(frozen=True, eq=False)
class Clip:
    name: str
    polygon: gpd.GeoDataFrame


class RasterGroup(RasterLayer):
    """A lazy cube of pass mosaics with a calendar view and an optional clip."""

    icon = "layers"
    clip = param.ClassSelector(class_=Clip, default=None, allow_None=True)
    excluded = param.List(default=[], item_type=int)
    freq = param.Selector(
        default="D",
        objects={
            "Day": "D",
            "Week": "W-MON",
            "Month": "MS",
            "Year": "YS",
            "Observation": None,
        },
        allow_None=True,
        label="Interval",
    )
    method = param.Selector(
        default="first",
        label="Composite",
        objects={
            "First valid": "first",
            "Last valid": "last",
            "Mean": "mean",
            "Median": "median",
        },
    )
    draw_params = (*RasterLayer.draw_params, "clip", "excluded", "freq", "method")
    summary_params = (*Layer.summary_params, "excluded", "band")

    def __init__(
        self,
        name: str,
        *,
        catalog: str,
        by: str | None,
        observations: list[Observation],
        sources: pd.DataFrame,
        tiles: dict[int, xr.Dataset],
        excluded: list[int],
    ):
        self.catalog = catalog
        self.by = by
        self.observations = observations
        self.sources = sources
        self._tiles = tiles
        self._limits = {}
        cube = mosaic_observations(observations, tiles, excluded)
        super().__init__(cube, name=name, alpha=1.0)
        self.excluded = excluded
        if any(cube[name].gs.flags for name in self.bands):
            self.param.method.objects = {"First valid": "first", "Last valid": "last"}
        self.param.watch(self._refresh_frames, ["freq", "method", "excluded"])
        self.param.watch(lambda _: self.clear_cache(), "clip")

    def _create_copy(self):
        copied = RasterGroup(
            self.name,
            catalog=self.catalog,
            by=self.by,
            observations=self.observations,
            sources=self.sources,
            tiles=self._tiles,
            excluded=list(self.excluded),
        )
        # The time selector must offer the copied interval before copying its date.
        copied.param.update(freq=self.freq, method=self.method)
        copied._limits = self._limits.copy()
        return copied

    def _fit_band_limits(self, values, percentiles):
        """Keep one scale across dates, starting with the first nonempty view."""
        key = self.band, percentiles
        if key not in self._limits:
            if not np.isfinite(values).any():
                return 0.0, 1.0
            self._limits[key] = super()._fit_band_limits(values, percentiles)
        return self._limits[key]

    @property
    def frames(self) -> xr.Dataset:
        """Return the active lazy composite. The original mosaics stay in data."""
        return self._frames

    def _refresh_frames(self, *events):
        self.clear_cache()
        if any(event.name == "excluded" for event in events):
            self.data = mosaic_observations(
                self.observations, self._tiles, self.excluded
            )
        self._offer_dates()

    def _offer_dates(self) -> None:
        """Index the same UTC intervals as GeoSave's lazy pixel composite."""
        if self.freq is None:
            self._frames = self.data
            self.buckets = self.observations
            self.date_labels = [obs.label for obs in self.observations]
        else:
            # Include the starting boundary, even for weeks starting on Monday.
            self._frames = self.data.gs.composite(
                self.freq, self.method, closed="left", label="left"
            )
            self.buckets = calendar_buckets(self.observations, self._frames)
            fmt = {
                "D": "%d %b %Y",
                "W-MON": "Week of %d %b %Y",
                "MS": "%b %Y",
                "YS": "%Y",
            }[self.freq]
            self.date_labels = [bucket.start.strftime(fmt) for bucket in self.buckets]

        dates = self.times
        self.param.time.objects = dict(zip(self.date_labels, dates, strict=True))
        # Keep the containing interval, or the first observation after its start.
        previous = self.time
        if previous is None:
            self.time = dates[0]
        elif self.freq:
            self.time = dates[
                max(0, np.searchsorted(dates, previous, side="right") - 1)
            ]
        else:
            self.time = dates[min(len(dates) - 1, np.searchsorted(dates, previous))]

    @property
    def observation(self) -> Observation:
        """Return the active time interval and all its source rows."""
        return self.buckets[self.times.index(self.time)]

    @property
    def summary(self) -> str:
        count = len(self.sources) - len(self.excluded)
        passes = len(self.observations)
        tiles = "1 raster" if count == 1 else f"{count} rasters"
        return f"{tiles} · 1 pass" if passes == 1 else f"{tiles} · {passes} passes"

    def show_source(self, row: int) -> None:
        """Jump to the interval containing a catalog row without changing visibility."""
        for date, bucket in zip(self.times, self.buckets, strict=True):
            if row in bucket.rows:
                self.time = date
                return

    def include_source(self, row: int, include: bool) -> None:
        """Enable or disable one original tile across all time intervals."""
        if include:
            self.excluded = [i for i in self.excluded if i != row]
        elif row not in self.excluded:
            self.excluded = [*self.excluded, row]

    def clip_to(self, polygon: gpd.GeoDataFrame, *, name: str) -> None:
        """Limit the map and subsequent analyses to one polygon on all dates.

        Args:
            polygon: One Polygon or MultiPolygon with a CRS, in any projection.
            name: Place label for the timeline and chart.

        Raises:
            ValueError: The feature is missing, invalid or has no CRS.
        """
        if len(polygon) != 1 or polygon.crs is None:
            raise ValueError("Choose one polygon with a CRS.")
        shape = polygon.geometry.iloc[0]
        if (
            shape is None
            or shape.geom_type not in ("Polygon", "MultiPolygon")
            or shape.is_empty
            or not shape.is_valid
        ):
            raise ValueError("Choose a valid polygon with a nonempty area.")
        self.clip = Clip(name, gpd.GeoDataFrame(geometry=polygon.geometry.copy()))

    def clear_clip(self) -> None:
        """Restore the whole mosaic, keeping the date, style and viewport."""
        self.clip = None

    def _read_pixels(self, geobox: GeoBox) -> xr.Dataset:
        sampled = super()._read_pixels(geobox)
        if self.clip is None:
            return sampled
        footprint = self.clip.polygon.gs.footprint.to_crs(geobox.crs)
        return sampled.where(rasterize(footprint, geobox).values)

    def draw(self, view: GeoBox | None) -> hv.Overlay:
        plot = super().draw(view)
        if self.clip is None:
            return plot
        outline = gv.Polygons(
            self.clip.polygon.to_crs(3857), crs=gv.tile_sources.OSM.crs
        ).opts(
            fill_alpha=0,
            line_color="#124954",
            line_width=2,
            backend_opts={"glyph_renderer.level": "annotation"},
            backend="bokeh",
        )
        return plot * outline

    def get_info(self):
        """Describe the shared group grid without attributing an Item's metadata to it."""
        grid = self.data.gs.geobox
        return {
            "Catalog": self.catalog,
            "CRS": self.data.gs.crs_name,
            "Size": f"{grid.width} × {grid.height}",
            "Bands": self.bands,
            "Group by": self.by or "Exact acquisition or period",
            "Overlap": "First valid pixel in original catalog order, per band",
            "Composite": self.method.title() if self.freq else "Original observations",
        }

    @property
    def density_unit(self) -> str | None:
        """Return the unit of the selected continuous mass density, if declared."""
        if self.is_rgb or self.legend is not None:
            return None
        unit = self.data[self.band].attrs.get("units")
        if unit in ("Mg/ha", "Mg ha-1", "Mg ha⁻¹", "t/ha", "t ha-1", "kg/m²", "kg/m2"):
            return unit
        return None

    @property
    def analysis_kind(self) -> Literal["biomass", "classes"] | None:
        """Choose an analysis from the displayed band's declared meaning."""
        legend = self.legend
        if legend and legend.class_map:
            return "classes"
        if self.density_unit:
            return "biomass"
        return None

    def class_area_series(self) -> pd.DataFrame:
        """Measure mapped hectares by class for each interval in the active cube.

        Returns:
            One row per interval with UTC bounds, source IDs, hectares by
            class ID, observed area and coverage of the clip or full grid.
            Unobserved intervals have an empty class mapping and zero coverage.

        Raises:
            ValueError: The displayed band has no mutually exclusive classes.
        """
        from ..analysis.area import polygon_hectares
        from ..analysis.classes import class_areas

        legend = self.legend
        if not legend or not legend.class_map:
            raise ValueError("Choose a band with one class per pixel.")
        class_map = legend.class_map
        class_ids = self.frames[self.band]
        grid = class_ids.gs.geobox
        clip = self.clip
        region = clip.polygon.to_crs(grid.crs.wkt).gs.footprint if clip else grid.extent
        polygon_ha = polygon_hectares(region, grid.enclosing(region))
        excluded = self.excluded
        rows = []
        for index, bucket in enumerate(self.buckets):
            ids = [
                str(self.sources.at[i, "id"]) for i in bucket.rows if i not in excluded
            ]
            areas = {}
            if ids:
                areas = class_areas(
                    class_ids.isel(time=index, drop=True), region, class_map
                )
            observed = min(sum(areas.values()), polygon_ha)
            rows.append(
                dict(
                    start=bucket.start,
                    end=bucket.end,
                    sources=", ".join(ids),
                    class_ha=areas,
                    observed_ha=observed,
                    polygon_ha=polygon_ha,
                    coverage=observed / polygon_ha,
                )
            )
        return pd.DataFrame(rows)

    def biomass_series(self) -> pd.DataFrame:
        """Measure the active composite on its native grid across the full timeline.

        Returns:
            A row per interval with UTC start and end, included Item IDs in
            priority order, unit, mean density, observed and polygon hectares,
            and coverage as a fraction. Missing means are NaN.

        Raises:
            ValueError: No polygon or no continuous mass density is selected.
        """
        from ..analysis.biomass import measure_biomass

        clip, unit = self.clip, self.density_unit
        if clip is None or unit is None:
            raise ValueError("Clip a density band with declared units to one polygon.")
        density, excluded = self.frames[self.band], self.excluded
        buckets = self.buckets
        rows = []
        polygon_ha = None
        for index, obs in enumerate(buckets):
            # Calendar gaps have no pixels to read. Reuse the polygon area.
            if obs.rows or polygon_ha is None:
                result = measure_biomass(
                    density.isel(time=index, drop=True), clip.polygon
                )
                polygon_ha = result.polygon_ha
                mean, observed, coverage = (
                    result.mean,
                    result.observed_ha,
                    result.coverage,
                )
            else:
                mean, observed, coverage = np.nan, 0.0, 0.0
            ids = [str(self.sources.at[i, "id"]) for i in obs.rows if i not in excluded]
            rows.append(
                dict(
                    start=obs.start,
                    end=obs.end,
                    sources=", ".join(ids),
                    unit=unit,
                    mean=mean,
                    observed_ha=observed,
                    polygon_ha=polygon_ha,
                    coverage=coverage,
                )
            )
        return pd.DataFrame(rows)
