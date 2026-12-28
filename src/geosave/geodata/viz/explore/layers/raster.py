"""Raster display choices, and the cached raster for the map view."""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
from threading import Lock
from typing import Literal, NamedTuple, cast

import geoviews as gv
import holoviews as hv
import numpy as np
import param
import xarray as xr
from odc.geo.geobox import GeoBox
from odc.geo.roi import roi_is_empty
from odc.geo.xr import xr_coords, xr_zeros

from geosave.geodata.viz.colors import colorize, display_colors
from geosave.geodata.conventions import PACKING_KEYS
from geosave.geodata.viz.contrast import (
    DEFAULT_CMAP,
    STRETCH_PERCENTILES,
    find_percentile_range,
    stretch_channels,
)

from ..blocks import (
    Block,
    BlockRange,
    find_blocks,
    merge_blocks,
    next_group,
    sample_window,
)
from ..mercator import (
    DEFAULT_VIEW_SHAPE,
    create_view,
    find_zoom_level,
    to_web_mercator,
)
from .layer import Layer, format_crs

# Offered in the colormap picker; any matplotlib, colorcet or bokeh name is accepted.
CMAPS = ["viridis", "cividis", "magma", "RdYlGn", "YlGn", "Spectral", "gray"]

# Largest side, in pixels, of the scene overview a composite's contrast fits.
OVERVIEW_SIZE = 256

# A complete float32 scene of this size costs at most 1 MiB per shown band.
FULL_SCENE_MAX_SIDE = 512

# Part of a view's width and height read on each side, so short pans need nothing.
VIEW_MARGIN = 0.25


def _mask_missing(band: xr.DataArray) -> xr.DataArray:
    """Mask missing values before converting a displayed band to float32."""
    nodata = band.gs.nodata
    if nodata is not None:
        band = band.where(band != nodata)

    # The display values are masked, so the stored codes no longer apply.
    band = band.copy(deep=False)
    for key in PACKING_KEYS:
        band.attrs.pop(key, None)
    return band


def _create_rgb(x, y, red, green, blue, shown) -> gv.RGB:
    """Return an RGB image on the map, transparent where `shown` is 0."""
    return gv.RGB(
        (x, y, red, green, blue, shown),
        crs=gv.tile_sources.OSM.crs,
        vdims=["R", "G", "B", "A"],
    )


def _fit_limits(values: np.ndarray, percentiles) -> tuple[float, float]:
    """Return the values at `percentiles` of the finite values, never empty.

    Unlike `find_stretch_limits`, a map keeps drawing: no values fit (0, 1),
    and flat values a range one wide.
    """
    limits = find_percentile_range(values, percentiles)
    if limits is None:
        return 0.0, 1.0
    low, high = limits
    return low, high if high > low else low + 1


class Selection(NamedTuple):
    """What a layer shows, fixed while its pixels are read in the background."""

    band: str
    bands: tuple[str, ...]
    time: np.datetime64 | None
    steps: tuple[tuple[str, int], ...]


# A part of one selection kept in memory: a block of the map, the whole of a
# small scene, or the overview a composite's contrast fits.
type Part = Block | Literal["scene", "overview"]


@dataclass(frozen=True, eq=False)
class Pixels:
    """What one image is drawn from. `blocks` is None for a whole small scene.

    `missing` blocks still show an earlier image, or nothing. `overview` holds
    the scene's values per band, when the contrast needs them.
    """

    selection: Selection
    blocks: BlockRange | None
    missing: frozenset[Block]
    window: xr.Dataset
    overview: np.ndarray | None


@dataclass(frozen=True, eq=False)
class PixelRead:
    """One background read: neighbouring blocks, and the scene or its overview.

    `blocks` is the range being filled, None for a small scene. `version`
    counts the changes of the layer's data. A read planned before the last
    change is out of date.
    """

    selection: Selection
    blocks: BlockRange | None
    regions: list[BlockRange]
    needs_scene: bool
    needs_overview: bool
    version: int

    @property
    def parts(self) -> set[Part]:
        """Return the parts this read brings."""
        parts: set[Part] = set()
        for region in self.regions:
            parts.update(region)
        if self.needs_scene:
            parts.add("scene")
        if self.needs_overview:
            parts.add("overview")
        return parts


class RasterLayer(Layer):
    """One raster on the map: a band through a colormap or its classes, or a composite.

    Display choices never change the raster's values or metadata.
    """

    icon = "grid_on"
    summary_params = (*Layer.summary_params, "time", "loading")

    draw_params = (
        *Layer.draw_params,
        "band",
        "rgb",
        "cmap",
        "clim",
        "stretch_percentiles",
        "time",
        "axis_positions",
    )
    legend_params = (
        "band",
        "rgb",
        "cmap",
        "clim",
        "fitted_clim",
        "stretch_percentiles",
    )

    cache_bytes = param.Integer(
        128 * 1024**2,
        bounds=(0, None),
        precedence=-1,
        doc="Byte budget for pixels kept to redraw recent views and dates.",
    )

    loading = param.Boolean(
        False, precedence=-1, doc="Whether a map is reading this raster's pixels."
    )

    band = param.Selector(default=None, allow_None=True, label="Display")
    rgb = param.Tuple(default=None, length=3, allow_None=True, precedence=-1)
    cmap = param.Selector(
        default=DEFAULT_CMAP, objects=CMAPS, check_on_set=False, label="Colormap"
    )
    stretch_percentiles = param.Range(
        STRETCH_PERCENTILES, bounds=(0.0, 100.0), label="Stretch percentiles"
    )
    clim = param.Range(None, allow_None=True, label="Color limits")
    fitted_clim = param.Range((0.0, 1.0), precedence=-1)
    time = param.Selector(default=None, allow_None=True, label="Date")
    axis_positions = param.Dict(default={}, precedence=-1)

    def __init__(
        self,
        raster,
        band=None,
        *,
        rgb=None,
        name=None,
        cmap=None,
        alpha=0.8,
        open_coarser: Callable[[int], xr.Dataset] | None = None,
    ):
        """Show one band, or a composite of three, of a raster with a grid.

        Args:
            raster: Dataset, or a DataArray with or without a `band` axis.
            band: Band shown first. None shows the declared composite, else
                the first band.
            rgb: Bands composited red, green and blue, overriding the
                raster's declared composite.
            name: Name in the layer list. None names it after what it shows.
            cmap: Colormap of a continuous band.
            alpha: Opacity over the basemap.
            open_coarser: Opens the same raster with pixels the given number of
                times larger, so a zoomed-out map reads a file's overviews.
                None always reads the raster's own pixels.

        Raises:
            ValueError: The raster has no grid or spatial band, its longitudes
                run past 180°, or both `band` and `rgb` are given.
            KeyError: `band` or an `rgb` channel is no spatial band.
        """
        # 1. A Dataset with a grid a web map can place
        if isinstance(raster, xr.DataArray):
            raster = (
                raster.to_dataset(dim="band")
                if "band" in raster.dims
                else raster.to_dataset(name=raster.name or "band")
            )
        self._check_mappable(raster)
        if band is not None and rgb is not None:
            raise ValueError("choose a band or RGB, not both")

        # 2. The spatial bands, and the band and composite chosen among them
        self.bands = list(raster.gs.spatial_vars)
        if not self.bands:
            raise ValueError("the raster has no spatial bands")
        self.data = raster[self.bands]
        self._open_coarser = open_coarser
        self._coarser_frames: dict[int, xr.Dataset] = {}
        self._opening = Lock()
        for choice in [band, *(rgb or ())]:
            if choice is not None and choice not in self.bands:
                raise KeyError(f"{choice!r} is not a spatial band")
        channels = raster.gs.rgb if rgb is None else rgb
        super().__init__(
            name=name or str(band or ("RGB" if channels else self.bands[0])),
            alpha=alpha,
            cmap=cmap or DEFAULT_CMAP,
        )

        # 3. What the sidebar offers: displays, colormaps, dates, other axes
        self._offer_bands(band, channels)
        if self.cmap not in self.param.cmap.objects:
            self.param.cmap.objects = [*CMAPS, self.cmap]
        self._offer_dates()
        # Labels of each axis besides the grid and time, such as a level, and
        # the position shown along each.
        self.axis_labels = self._read_axes(raster)
        self.axis_positions = {axis: 0 for axis in self.axis_labels}
        self.fitted_clim = (0.0, 1.0)
        # The map's extent of this raster, in Web Mercator metres.
        self.bbox = to_web_mercator(raster.gs.geobox.extent)

        # 4. Drawing caches: parts read, least recently used first, the pixels
        #    last read or drawn, and the image drawn from them with its contrast
        self._scene_grid = self._full_scene_grid(raster.gs.geobox)
        self._version = 0
        self._cache: dict[tuple[Selection, Part], np.ndarray] = {}
        self._latest: Pixels | None = None
        self._started: Selection | None = None
        self._fitted_for = None
        self._drawn_raster = None
        self._drawn_image = None
        self._drawn_band = None
        self._contrast_key = None
        self._contrasted_image = None

    @staticmethod
    def _check_mappable(raster: xr.Dataset) -> None:
        """Refuse a raster a web map cannot place."""
        bounds = raster.gs.geobox.boundingbox
        if raster.gs.crs is None:
            raise ValueError("a map needs the raster's CRS")
        if raster.gs.crs.geographic and bounds.right > 180:
            # Web Mercator reads longitudes past 180° as the ones they wrap to,
            # so a 0-360° grid would draw on the wrong ground.
            raise ValueError(
                f"longitudes run to {bounds.right:g}°; wrap them into -180..180 "
                'first: raster.assign_coords(x=(raster.x + 180) % 360 - 180).sortby("x")'
            )

    def _offer_bands(self, band: str | None, channels) -> None:
        """Offer each band, and the composite first when there is one; show `band`."""
        self.composite = None
        choices = list(self.bands)
        if channels:
            # The composite's label, unless a band already carries it
            self.composite = "RGB"
            while self.composite in self.bands:
                self.composite += " composite"
            choices = [self.composite, *choices]
        self.param.band.objects = choices
        self.rgb = tuple(channels) if channels else None
        self.band = band if band is not None else (self.composite or self.bands[0])
        self.param.band.allow_None = False

    def _offer_dates(self) -> None:
        """Show the first acquisition and label each with its exact timestamp."""
        dates = self.times
        self.param.time.objects = {
            str(np.datetime_as_string(date, unit="auto")): date for date in dates
        }
        self.time = dates[0] if dates else None

    def _read_axes(self, raster: xr.Dataset) -> dict[str, list[str]]:
        """Return the labels of each band axis besides the grid and time."""
        spatial = raster.gs.spatial_dims or ()
        axes = {}
        for name in self.bands:
            for dim in raster[name].dims:
                if dim in spatial or dim == "time" or dim in axes:
                    continue
                labels = raster[name].get_index(dim)
                axes[str(dim)] = [str(label) for label in labels]
        return axes

    @property
    def frames(self) -> xr.Dataset:
        """Return the raster on the time axis used for display and analysis."""
        return self.data

    @property
    def times(self) -> list[np.datetime64]:
        """Return the raster's dates, in order; empty when it has none."""
        if "time" not in self.frames.dims:
            return []
        return list(self.frames.time.values)

    @property
    def summary(self) -> str:
        """Show the acquisition, band count and approximate pixel size."""
        grid = self.data.gs.geobox
        resolution = abs(grid.resolution.x)
        noun = "band" if len(self.bands) == 1 else "bands"
        if grid.crs.geographic:
            # Analysts judge pixels in metres: a degree of longitude at the centre.
            latitude = grid.extent.centroid.to_crs("EPSG:4326").coords[0][1]
            metres = resolution * 111_320 * np.cos(np.radians(latitude))
            size = f"~{metres:.3g} m"
        else:
            unit = grid.crs.units[1]
            if unit == "metre":
                unit = "m"
            size = f"{resolution:.4g} {unit}"

        summary = f"{len(self.bands)} {noun} · {size}"
        if self.time is not None:
            return f"{np.datetime_as_string(self.time, unit='auto')} · {summary}"
        return summary

    @property
    def caption(self) -> str | None:
        """Return the composite's channels, such as `RGB composite · B04 / B03 / B02`."""
        if not self.is_rgb:
            return None
        assert self.rgb is not None
        return "RGB composite · " + " / ".join(self.rgb)

    @property
    def swatches(self) -> dict[str, str] | None:
        """Return each class's colour by its name, when the band lists classes."""
        if self.class_map is None:
            return None
        color_map = display_colors(self.data[self.band])
        return {title: color_map[code] for code, title in self.class_map.items()}

    @property
    def ramp(self) -> tuple[str, str, tuple[float, float] | None] | None:
        """Return the band, colormap and limits of a continuous band."""
        if self.is_rgb or self.swatches is not None:
            return None
        title = str(self.band)
        units = self.data[self.band].gs.units
        if units:
            title += f" ({units})"
        low, high = self.stretch_percentiles
        if self.clim is None and (low, high) != (0, 100):
            # Values past the stretch take the end colours.
            title += f" · {low:g}–{high:g}% stretch"
        return title, self.cmap, self.clim or self.fitted_clim

    def _create_copy(self):
        return RasterLayer(
            self.data, name=self.name, rgb=self.rgb, open_coarser=self._open_coarser
        )

    @property
    def is_rgb(self):
        """Return whether the declared or explicitly supplied composite is selected."""
        return self.band == self.composite

    @property
    def class_map(self) -> dict[int, str] | None:
        """Return the selected band's class names by ID, if it has classes."""
        return None if self.is_rgb else self.data[self.band].gs.class_map

    @property
    def selection(self) -> Selection:
        """Return the bands, date and axis positions chosen now."""
        bands = (str(self.band),)
        if self.is_rgb:
            assert self.rgb is not None
            bands = tuple(dict.fromkeys(self.rgb))
        steps = tuple(sorted(self.axis_positions.items()))
        return Selection(str(self.band), bands, self.time, steps)

    def select_shown_bands(
        self, frames: xr.Dataset | None = None, selection: Selection | None = None
    ) -> xr.Dataset:
        """Select a date, steps and bands without reading raster values.

        Args:
            frames: Coarser copy of `frames` to select from. None uses the
                raster's own pixels.
            selection: What to select. None uses the current choices.
        """
        if selection is None:
            selection = self.selection
        data = (self.frames if frames is None else frames)[list(selection.bands)]

        steps = {}
        for axis, position in selection.steps:
            if axis in data.dims:
                steps[axis] = position

        if "time" in data.dims:
            data = data.sel(time=selection.time)
        return data.isel(steps)

    def _full_scene_grid(self, source: GeoBox) -> GeoBox | None:
        """Use a single display image when both source and projected grid are small."""
        if min(source.shape) < 2 or max(source.shape) > FULL_SCENE_MAX_SIDE:
            return None
        if source.crs == self.bbox.crs and source.axis_aligned:
            return source
        # Use the Explorer's clipped, dateline-aware bounds for the output.
        projected = source.to_crs("EPSG:3857", resolution="fit").enclosing(self.bbox)
        if min(projected.shape) >= 2 and max(projected.shape) <= FULL_SCENE_MAX_SIDE:
            return projected
        return None

    def covers_view(self, view: GeoBox) -> bool:
        """Whether the drawn image can serve this viewport at the requested detail."""
        latest = self._latest
        return (
            latest is not None
            and latest.window is self._drawn_raster
            and self._can_draw(latest, view)
        )

    def lacks_pixels(self, view: GeoBox) -> bool:
        """Whether part of this viewport is not in memory yet."""
        return bool(self._missing_parts(self.selection, self._view_blocks(view)))

    @property
    def _fits_overview(self) -> bool:
        """Whether the contrast comes from the whole scene, not from chosen limits."""
        return self.is_rgb and self.clim is None

    def _view_blocks(self, view: GeoBox, margin: float = 0) -> BlockRange | None:
        """Return the blocks under a view, widened by a part of its size.

        None when a small scene is drawn whole.
        """
        if self._scene_grid is not None:
            return None
        bounds = view.boundingbox
        bounds = bounds.buffered(bounds.span_x * margin, bounds.span_y * margin)
        return find_blocks(bounds, find_zoom_level(view))

    def _can_draw(self, pixels: Pixels, view: GeoBox) -> bool:
        """Whether pixels show the current selection over all of a view."""
        if pixels.selection != self.selection:
            return False
        if self._fits_overview and pixels.overview is None:
            return False
        needed = self._view_blocks(view)
        if pixels.blocks is None or needed is None:
            return True
        return pixels.blocks.covers(needed) and pixels.missing.isdisjoint(needed)

    def _missing_parts(
        self, selection: Selection, blocks: BlockRange | None
    ) -> set[Part]:
        """Return the parts an image of these blocks lacks, marking the rest as used."""
        parts: list[Part] = ["scene"] if blocks is None else list(blocks)
        if blocks is not None and self._fits_overview:
            # A small scene is its own overview.
            parts.append("overview")
        missing = set()
        for part in parts:
            values = self._cache.pop((selection, part), None)
            if values is None:
                missing.add(part)
            else:
                self._cache[selection, part] = values
        return missing

    def _find_pixels(self, view: GeoBox) -> Pixels | None:
        """Return the pixels that can draw this view from memory, if any."""
        latest = self._latest
        if latest is not None and not self._can_draw(latest, view):
            latest = None
        if latest is not None and not latest.missing:
            return latest

        selection = self.selection
        blocks = self._view_blocks(view, VIEW_MARGIN)
        missing = self._missing_parts(selection, blocks)
        if missing and latest is not None:
            # The margin joins the image once it is complete.
            return latest
        if missing & self._missing_parts(selection, self._view_blocks(view)):
            return None
        self._latest = self._join_parts(selection, blocks, missing)
        return self._latest

    def _find_partial(self, view: GeoBox) -> Pixels | None:
        """Return the pixels read so far over the last image, while a view fills in.

        None while the last image shows another band or date, which must not mix.
        """
        latest = self._latest
        selection = self.selection
        if latest is None and self._contrasted_image is not None:
            return None
        if latest is not None and latest.selection != selection:
            return None

        blocks = self._view_blocks(view, VIEW_MARGIN)
        missing = self._missing_parts(selection, blocks)
        if blocks is None or "overview" in missing or missing.issuperset(blocks):
            return None
        if latest is None or (latest.blocks, latest.missing) != (blocks, missing):
            self._latest = self._join_parts(selection, blocks, missing)
        return self._latest

    def _plan_parts(
        self,
        selection: Selection,
        blocks: BlockRange | None,
        parts: Iterable[Part],
    ) -> PixelRead:
        """Return one read of the given parts."""
        parts = set(parts)
        return PixelRead(
            selection,
            blocks,
            regions=merge_blocks(part for part in parts if isinstance(part, Block)),
            needs_scene="scene" in parts,
            needs_overview="overview" in parts,
            version=self._version,
        )

    def plan_read(
        self, view: GeoBox | None, reading: Collection[PixelRead] = ()
    ) -> PixelRead | None:
        """Return the next read for a view, or None when nothing is left to start.

        One read covers a few blocks, nearest the centre first. Planning again
        after each one drops the rest of a view the map has left.

        Args:
            view: The map's grid. None is the whole raster.
            reading: Reads already under way, whose parts are left out.
        """
        view = view or self._whole_view()
        latest = self._latest
        if latest is not None and not latest.missing and self._can_draw(latest, view):
            self._started = None
            return None

        selection = self.selection
        started = self._started

        # Finish a date passed during playback. A slow connection would
        # otherwise start every date and never show one.
        if (
            started is not None
            and started != selection
            and started[:2] == selection[:2]
        ):
            read = self._plan_next(started, view, self._view_blocks(view), reading)
            if read is not None:
                return read

        blocks = self._view_blocks(view, VIEW_MARGIN)
        read = self._plan_next(selection, view, blocks, reading)
        if read is not None:
            self._started = selection
        return read

    def drop_started(self) -> None:
        """Stop finishing the date begun last, after its read failed."""
        self._started = None

    def _plan_next(
        self,
        selection: Selection,
        view: GeoBox,
        blocks: BlockRange | None,
        reading: Collection[PixelRead],
    ) -> PixelRead | None:
        """Return the next read that fills a range of blocks, if it lacks any."""
        missing = self._missing_parts(selection, blocks)
        for read in reading:
            if read.selection == selection and self.is_current(read):
                missing -= read.parts
        if not missing:
            return None
        # Nothing can be drawn without the contrast, so the overview goes first.
        if "overview" in missing:
            return self._plan_parts(selection, blocks, ["overview"])
        if blocks is None:
            return self._plan_parts(selection, blocks, missing)

        in_view = self._view_blocks(view)
        assert in_view is not None
        group = next_group((p for p in missing if isinstance(p, Block)), in_view)
        return self._plan_parts(selection, blocks, group)

    def read_pixels(self, read: PixelRead) -> dict[Part, np.ndarray]:
        """Read the planned parts without changing the layer, so a thread can run it."""
        parts: dict[Part, np.ndarray] = {}
        for region in read.regions:
            values = self._read_values(region.grid, read.selection)
            for block in region:
                # A copy, so dropping one block frees its memory.
                parts[block] = values[:, *region.window(block)].copy()

        if read.needs_scene:
            assert self._scene_grid is not None
            parts["scene"] = self._read_values(self._scene_grid, read.selection)
        if read.needs_overview:
            parts["overview"] = self._read_values(self._overview_grid(), read.selection)
        return parts

    def _read_values(self, grid: GeoBox, selection: Selection) -> np.ndarray:
        """Read the selected bands onto a grid as float32 `(band, y, x)`."""
        raster = self._read_raster(grid, selection)
        return np.stack([raster[name].values for name in selection.bands])

    def _join_parts(
        self, selection: Selection, blocks: BlockRange | None, missing: set[Part]
    ) -> Pixels:
        """Lay the parts in memory out as one raster, over the last image."""
        if blocks is None:
            assert self._scene_grid is not None
            grid = self._scene_grid
            values = overview = self._cache[selection, "scene"]
        else:
            grid = blocks.grid
            overview = self._cache.get((selection, "overview"))
            latest = self._latest
            if missing and latest is not None and latest.selection == selection:
                under = np.stack([latest.window[b].values for b in selection.bands])
                values = sample_window(under, latest.window.odc.geobox, grid)
            else:
                shape = (len(selection.bands), *grid.shape)
                values = np.full(shape, np.nan, dtype="float32")
            for block in blocks:
                if block not in missing:
                    values[:, *blocks.window(block)] = self._cache[selection, block]

        bands = {}
        for name, band in zip(selection.bands, values, strict=True):
            bands[name] = (grid.dimensions, band)
        window = xr.Dataset(bands, coords=xr_coords(grid))
        gaps = frozenset(part for part in missing if isinstance(part, Block))
        return Pixels(selection, blocks, gaps, window, overview)

    def is_current(self, read: PixelRead) -> bool:
        """Whether the layer's data is unchanged since the read was planned."""
        return read.version == self._version

    def store_pixels(self, read: PixelRead, parts: dict[Part, np.ndarray]) -> None:
        """Keep the parts for drawing, unless the data changed while they were read."""
        if not self.is_current(read):
            return
        for part, values in parts.items():
            self._cache[read.selection, part] = values
        self._trim_cache(read)

        # A date passed during playback is drawn once it is complete.
        if read.selection != self.selection and not self._missing_parts(
            read.selection, read.blocks
        ):
            self._latest = self._join_parts(read.selection, read.blocks, set())

    def read_view_raster(self, view: GeoBox) -> xr.Dataset:
        """Return the pixels around a view, reading them now if needed."""
        pixels = self._find_pixels(view)
        if pixels is None:
            blocks = self._view_blocks(view, VIEW_MARGIN)
            missing = self._missing_parts(self.selection, blocks)
            read = self._plan_parts(self.selection, blocks, missing)
            self.store_pixels(read, self.read_pixels(read))
            pixels = self._find_pixels(view)
        assert pixels is not None
        return pixels.window

    @param.depends("cache_bytes", watch=True)
    def _apply_budget(self):
        if hasattr(self, "_cache"):
            self._trim_cache()

    def _trim_cache(self, read: PixelRead | None = None) -> None:
        """Drop the least recently used parts past the byte budget.

        The view being read may exceed it. Dropping its blocks would read them
        again without end.
        """
        size = sum(values.nbytes for values in self._cache.values())
        for selection, part in list(self._cache):
            if size <= self.cache_bytes:
                return
            if read is not None and selection == read.selection:
                if part in ("scene", "overview") or part in set(read.blocks or ()):
                    continue
            size -= self._cache.pop((selection, part)).nbytes

    def _discard_pixels(self) -> None:
        """Forget values read from data that changed. The drawn image stays up."""
        self._version += 1
        self._cache.clear()
        self._latest = None
        self._started = None

    def clear_cache(self) -> None:
        """Release the pixels and the drawn image."""
        self._discard_pixels()
        self._drawn_raster = None
        self._drawn_image = None
        self._drawn_band = None
        self._contrast_key = None
        self._contrasted_image = None

    def _find_frames(self, geobox: GeoBox, bands: tuple[str, ...]) -> xr.Dataset:
        """Return the coarsest frames at least as detailed as `geobox`."""
        # Averaged overviews hold class IDs that no pixel has.
        has_classes = any(self.data[name].gs.class_map for name in bands)
        if self._open_coarser is None or has_classes:
            return self.frames

        grid = self.frames.gs.geobox
        footprint = geobox.project(grid.extent).boundingbox
        ratio = min(grid.width / footprint.span_x, grid.height / footprint.span_y)
        if ratio < 2:
            return self.frames

        # COG overviews halve the size at each level.
        shrink = 2 ** int(math.log2(ratio))
        # A change of interval replaces this dict while a thread may fill it.
        coarser_frames = self._coarser_frames
        with self._opening:
            if shrink not in coarser_frames:
                coarser_frames[shrink] = self._open_coarser(shrink)
        return coarser_frames[shrink]

    def _read_raster(
        self, geobox: GeoBox, selection: Selection | None = None
    ) -> xr.Dataset:
        """Read the selected bands, by default the shown ones, onto a grid."""
        if selection is None:
            selection = self.selection
        frames = self._find_frames(geobox, selection.bands)
        shown = self.select_shown_bands(frames, selection)
        variables = {}
        for name, band in shown.data_vars.items():
            variables[name] = _mask_missing(band).variable
        floats = shown.assign(variables).astype("float32")

        # Crop first, then reproject once. A lazy reproject inherits the source's
        # chunk size, which makes thousands of tasks for a finely chunked raster.
        grid = floats.gs.geobox
        roi = grid.overlap_roi(grid.enclosing(geobox.extent))
        if roi_is_empty(roi):
            # A district selected in a different table can be outside every tile.
            blank = xr_zeros(geobox, dtype="float32") + np.nan
            return xr.Dataset({name: blank for name in shown.data_vars})
        covered = floats.isel(
            dict(zip(floats.gs.spatial_dims, roi, strict=True))
        ).compute()
        return covered.gs.reproject(geobox)

    def _draw_raster(self, view_raster):
        """Draw the sampled view: a band's values, its classes' colours, or a composite."""
        if not view_raster.data_vars:
            return hv.Overlay([gv.Image([], crs=gv.tile_sources.OSM.crs)])

        x, y = view_raster.x.values, view_raster.y.values
        if self.is_rgb:
            # The channels as read; `_stretch` maps them onto colours
            assert self.rgb is not None
            red, green, blue = (view_raster[name].values for name in self.rgb)
            shown = np.isfinite(np.stack([red, green, blue])).all(axis=0)
            return hv.Overlay(
                [_create_rgb(x, y, red, green, blue, shown.astype("float32"))]
            )

        if self.class_map is not None:
            # Classes take their legend's colours, as `.gs.plot` draws them;
            # a pixel no class names is transparent.
            class_ids = view_raster[self.band].copy(deep=False)
            class_ids.gs.class_map = self.class_map
            class_ids.gs.color_map = self.data[self.band].gs.color_map
            red, green, blue = colorize(class_ids).values
            shown = np.isfinite(red).astype("float32")
            red, green, blue = (
                np.nan_to_num(channel) for channel in (red, green, blue)
            )
            return hv.Overlay([_create_rgb(x, y, red, green, blue, shown)])

        # A continuous band's values, which the colormap colours
        values = view_raster[self.band].values
        # A missing observation has no range for HoloViews to infer.
        image = (x, y, values) if np.isfinite(values).any() else []
        return hv.Overlay(
            [gv.Image(image, crs=gv.tile_sources.OSM.crs, vdims=[self.band])]
        )

    def _whole_view(self) -> GeoBox:
        """Return a view of the whole raster, for a map without a viewport."""
        box = self.bbox
        return create_view(
            (box.left, box.right), (box.bottom, box.top), DEFAULT_VIEW_SHAPE
        )

    def draw(self, view: GeoBox | None) -> hv.Overlay:
        """Return the view raster in the layer's contrast and style.

        Values are read again only past the cache, and stretched again only
        when they or the contrast change. None draws the whole raster.
        """
        self.read_view_raster(view or self._whole_view())
        return self.draw_loaded(view)

    def draw_loaded(self, view: GeoBox | None) -> hv.Overlay:
        """Draw from memory. New blocks cover the last image as they arrive."""
        view = view or self._whole_view()
        pixels = self._find_pixels(view) or self._find_partial(view)
        if pixels is None and self._latest is not None:
            # Follow a date being played, or a zoom passed on the way.
            shown = self._latest.selection
            if shown[:2] == self.selection[:2] and (
                self._latest.overview is not None or not self._fits_overview
            ):
                pixels = self._latest

        if pixels is not None:
            # The same raster draws the same element, which the map does not resend.
            if pixels.window is not self._drawn_raster:
                self._drawn_image = self._draw_raster(pixels.window)
                self._drawn_raster = pixels.window
                self._drawn_band = self.band
            contrasted = self._stretch(
                self._drawn_image,
                self.clim,
                self.stretch_percentiles,
                pixels.overview,
                is_complete=not pixels.missing,
            )
            return self._style(contrasted)

        if self._contrasted_image is not None:
            return self._style(self._contrasted_image)
        return self._style(self._draw_blank())

    def _draw_blank(self) -> hv.Overlay:
        """Draw a transparent image of the kind the pixels will replace."""
        box = self.bbox
        grid = create_view((box.left, box.right), (box.bottom, box.top), (2, 2))
        empty = xr_zeros(grid, dtype="float32") + np.nan
        blank = xr.Dataset({name: empty for name in self.selection.bands})
        return self._draw_raster(blank)

    def _overview_grid(self) -> GeoBox:
        """Return the small grid of the whole scene that a composite's contrast fits."""
        grid = self.data.gs.geobox
        return GeoBox.from_bbox(
            grid.boundingbox,
            shape=(min(OVERVIEW_SIZE, grid.height), min(OVERVIEW_SIZE, grid.width)),
            tight=True,
        )

    def _stretch(self, plot, clim, percentiles, overview, *, is_complete):
        """Apply the contrast: per channel for a composite, a colormap range for a band.

        The last result is reused while the raster and contrast are unchanged.
        """
        element = plot.values()[0]
        data = element.data

        if self._contrast_key is not None and self._contrasted_image is not None:
            previous, limits, previous_percentiles = self._contrast_key
            if (
                previous is data
                and limits == clim
                and previous_percentiles == percentiles
            ):
                return self._contrasted_image

        if self.is_rgb:
            plot = self._stretch_composite(element, clim, percentiles, overview)
        elif self.class_map is None:
            # A band's range comes from the view raster; classes need none.
            # Keep one range while blocks arrive, and fit it again at the end.
            if is_complete or self._fitted_for != (self.band, percentiles):
                values = element.dimension_values(element.vdims[0], flat=False)
                self.fitted_clim = self._fit_band_limits(
                    values, percentiles, is_complete=is_complete
                )
                self._fitted_for = (self.band, percentiles)

        self._contrasted_image = cast(
            "hv.Overlay",
            plot.opts(hv.opts.Image(clim=clim or self.fitted_clim, backend="bokeh")),
        )
        self._contrast_key = (data, clim, percentiles)
        return self._contrasted_image

    def _fit_band_limits(self, values, percentiles, *, is_complete):
        """Fit contrast to the visible pixels of a continuous band."""
        return _fit_limits(values, percentiles)

    def _stretch_composite(self, element, clim, percentiles, overview):
        """Stretch each channel of a composite onto [0, 1], by `clim` or the overview."""
        channels = np.stack(
            [element.dimension_values(dim, flat=False) for dim in element.vdims[:3]]
        )
        if not channels.size:
            return hv.Overlay([element])

        limits = [clim] * 3
        if clim is None:
            # Fit each channel to the whole scene, so panning keeps the colours.
            assert self.rgb is not None
            bands = self.selection.bands
            limits = [
                _fit_limits(overview[bands.index(name)], percentiles)
                for name in self.rgb
            ]
        self.fitted_clim = (
            min(low for low, _ in limits),
            max(high for _, high in limits),
        )

        stretched = np.empty_like(channels, dtype="float32")
        for position, channel_limits in enumerate(limits):
            stretched[position] = stretch_channels(channels[position], channel_limits)

        x = element.dimension_values(element.kdims[0], expanded=False)
        y = element.dimension_values(element.kdims[1], expanded=False)
        shown = element.dimension_values("A", flat=False)
        return hv.Overlay([element.clone((x, y, *stretched, shown))])

    def _style(self, plot: hv.Overlay) -> hv.Overlay:
        styled = plot.opts(
            hv.opts.Image(
                alpha=self.alpha,
                visible=self.visible,
                cmap=self.cmap,
                # Name the value only: the map's x and y are Web Mercator metres.
                tools=["hover"],
                hover_tooltips=[(self._drawn_band or self.band, "@image")],
                backend="bokeh",
            ),
            hv.opts.RGB(alpha=self.alpha, visible=self.visible, backend="bokeh"),
        )
        return cast("hv.Overlay", styled)

    def get_info(self):
        """Return the source grid and band metadata without computing raster values."""
        grid = self.data.gs.geobox
        return {
            "CRS": format_crs(self.data.gs.crs),
            "Size": f"{grid.width} × {grid.height}",
            "Bands": self.bands,
            "RGB": self.rgb,
            "Attributes": dict(self.data.attrs),
            "Variables": {name: dict(self.data[name].attrs) for name in self.bands},
        }
