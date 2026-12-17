"""Raster display choices, and the cached pixels of the map's view."""

from __future__ import annotations

from typing import cast

import geoviews as gv
import holoviews as hv
import numpy as np
import param
import xarray as xr
from odc.geo.geobox import GeoBox
from odc.geo.roi import roi_is_empty
from odc.geo.xr import xr_zeros

from geosave.geodata.raster.attrs import stamp_attrs
from geosave.geodata.raster.rules import common as common_rules
from geosave.geodata.raster.transform.packing import mask_missing
from geosave.geodata.viz.contrast import (
    DEFAULT_CMAP,
    STRETCH_PERCENTILES,
    find_percentile_range,
    stretch_channels,
)

from ..mercator import (
    DEFAULT_VIEW_SHAPE,
    create_view,
    create_zoom_grid,
    find_zoom_level,
    to_web_mercator,
)
from .layer import Layer

# Offered in the colormap picker; any matplotlib, colorcet or bokeh name is accepted.
CMAPS = ["viridis", "cividis", "magma", "RdYlGn", "YlGn", "Spectral", "gray"]

# Largest side, in pixels, of the scene overview a composite's contrast fits.
OVERVIEW_SIZE = 256

# A complete float32 scene of this size costs at most 1 MiB per shown band.
FULL_SCENE_MAX_SIDE = 512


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


class RasterLayer(Layer):
    """One raster on the map: a band through a colormap or its classes, or a composite.

    Display choices never change the raster's pixels or metadata.
    """

    icon = "grid_on"
    summary_params = (*Layer.summary_params, "time")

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
        doc="Byte budget for reusable viewport pixel windows.",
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

        Raises:
            ValueError: The raster has no grid or spatial band, its longitudes
                run past 180°, or both `band` and `rgb` are given.
            KeyError: `band` or an `rgb` channel is no spatial band.
        """
        # 1. A Dataset with a grid a web map can place
        if isinstance(raster, xr.DataArray):
            raster = (
                raster.gs.to_dataset(dim="band")
                if "band" in raster.dims
                else raster.to_dataset(name=raster.name or "band")
            )
        self._check_mappable(raster)
        if band is not None and rgb is not None:
            raise ValueError("choose a band or RGB, not both")
        self.data = raster

        # 2. The spatial bands, and the band and composite chosen among them
        self.bands = []
        for band_name, variable in raster.data_vars.items():
            if variable.gs.spatial_dims is not None:
                self.bands.append(str(band_name))
        if not self.bands:
            raise ValueError("the raster has no spatial bands")
        for choice in [band, *(rgb or ())]:
            if choice is not None and choice not in self.bands:
                raise KeyError(f"{choice!r} is not a spatial band")
        channels = rgb
        if channels is None:
            channels = raster.gs.rgb
        if channels is not None and any(name not in self.bands for name in channels):
            raise KeyError("the declared RGB includes a non-spatial band")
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

        # 4. Drawing caches: pixels read at one zoom level around the view and
        #    the selection they show, the contrast applied, and the RGB overview
        self._scene_grid = self._full_scene_grid(raster.gs.geobox)
        self._pixel_windows = []
        self._cached_pixels = None
        self._cached_zoom = None
        self._cached_selection = None
        self._drawn_pixels = None
        self._drawn_image = None
        self._contrast_key = None
        self._contrasted_image = None
        self._overview = None
        self._overview_selection = None

    @staticmethod
    def _check_mappable(raster: xr.Dataset) -> None:
        """Refuse a raster a web map cannot place."""
        raster.gs.validate(common_rules.georeferenced)
        bounds = raster.gs.bounds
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
        legend = self.legend
        if self.is_rgb or legend is None or not legend.class_map:
            return None
        swatches = {}
        color_map = self.data[self.band].gs.color_map or {}
        for class_id, title in legend.class_map.items():
            swatches[str(title)] = color_map[class_id]
        return swatches

    @property
    def ramp(self) -> tuple[str, str, tuple[float, float] | None] | None:
        """Return the band, colormap and limits of a continuous band."""
        if self.is_rgb or self.swatches is not None:
            return None
        title = str(self.band)
        units = self.data[self.band].attrs.get("units")
        if units:
            title += f" ({units})"
        low, high = self.stretch_percentiles
        if self.clim is None and (low, high) != (0, 100):
            # Values past the stretch take the end colours.
            title += f" · {low:g}–{high:g}% stretch"
        return title, self.cmap, self.clim or self.fitted_clim

    def _create_copy(self):
        return RasterLayer(self.data, name=self.name, rgb=self.rgb)

    @property
    def is_rgb(self):
        """Return whether the declared or explicitly supplied composite is selected."""
        return self.band == self.composite

    @property
    def legend(self):
        """Return the selected band's CF flags, which name its classes, if any."""
        return self.data[self.band].gs.flags if not self.is_rgb else None

    def select_shown_bands(self):
        """Select the current date, steps and bands without reading pixels."""
        if self.is_rgb:
            assert self.rgb is not None
            names = list(dict.fromkeys(self.rgb))
        else:
            names = [self.band]
        data = self.frames[names]

        steps = {}
        for axis, position in self.axis_positions.items():
            if axis in data.dims:
                steps[axis] = position

        if "time" in data.dims:
            data = data.sel(time=self.time)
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
        """Whether the active image can serve this viewport at the requested detail."""
        return (
            self._drawn_pixels is not None
            and self._drawn_pixels is self._active_pixels(view)
        )

    def _active_pixels(self, view: GeoBox) -> xr.Dataset | None:
        pixels = self._cached_pixels
        if pixels is None or self._scene_grid is not None:
            return pixels
        bounds = view.boundingbox
        cached = pixels.odc.geobox.boundingbox
        if self._cached_zoom == find_zoom_level(view) and (cached & bounds) == bounds:
            return pixels
        return None

    def read_view_pixels(self, view: GeoBox) -> xr.Dataset:
        """Reuse the compact scene or read a padded window for this viewport.

        Windows are keyed by band, date, axis positions and zoom.
        Styling does not invalidate pixels.
        The active render may exceed the budget; oversized windows are not
        retained as historical windows. The active window still supports pans
        and styling. Rendered images and the RGB overview are separate.
        """
        selection = (
            self.band,
            self.rgb,
            self.time,
            tuple(sorted(self.axis_positions.items())),
        )
        if selection != self._cached_selection:
            self._cached_pixels = None
        self._cached_selection = selection
        active = self._active_pixels(view)
        if active is not None:
            return active
        zoom = None if self._scene_grid is not None else find_zoom_level(view)
        key = (selection, zoom)
        bounds = view.boundingbox
        for position in range(len(self._pixel_windows) - 1, -1, -1):
            cached_key, cached = self._pixel_windows[position]
            if cached_key != key:
                continue
            if (
                self._scene_grid is None
                and (cached.odc.geobox.boundingbox & bounds) != bounds
            ):
                continue
            self._pixel_windows.append(self._pixel_windows.pop(position))
            self._cached_pixels = cached
            self._cached_zoom = zoom
            return cached

        if zoom is None:
            assert self._scene_grid is not None
            pixels = self._read_pixels(self._scene_grid)
        else:
            padded = bounds.buffered(bounds.span_x / 2, bounds.span_y / 2)
            pixels = self._read_pixels(create_zoom_grid(padded, zoom))
        self._cached_pixels = pixels
        self._cached_zoom = zoom
        if pixels.nbytes <= self.cache_bytes:
            self._pixel_windows.append((key, pixels))
            self._trim_cache()
        return pixels

    @param.depends("cache_bytes", watch=True)
    def _trim_cache(self):
        if not hasattr(self, "_pixel_windows"):
            return
        size = sum(pixels.nbytes for _, pixels in self._pixel_windows)
        while size > self.cache_bytes and self._pixel_windows:
            _, pixels = self._pixel_windows.pop(0)
            size -= pixels.nbytes

    def clear_cache(self) -> None:
        """Release viewport, rendered, contrast and overview buffers."""
        self._pixel_windows.clear()
        self._cached_pixels = None
        self._cached_selection = None
        self._cached_zoom = None
        self._drawn_pixels = None
        self._drawn_image = None
        self._contrast_key = None
        self._contrasted_image = None
        self._overview = None
        self._overview_selection = None

    def _read_pixels(self, geobox: GeoBox) -> xr.Dataset:
        """Read the shown bands onto the view's grid."""
        shown = self.select_shown_bands()
        variables = {}
        for name, band in shown.data_vars.items():
            variables[name] = mask_missing(band).variable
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

    def _draw_pixels(self, sampled):
        """Draw the sampled view: a band's values, its classes' colours, or a composite."""
        if not sampled.data_vars:
            return hv.Overlay([gv.Image([], crs=gv.tile_sources.OSM.crs)])

        x, y = sampled.x.values, sampled.y.values
        if self.is_rgb:
            # The channels as read; `_stretch` maps them onto colours
            assert self.rgb is not None
            red, green, blue = (sampled[name].values for name in self.rgb)
            shown = np.isfinite(np.stack([red, green, blue])).all(axis=0)
            return hv.Overlay(
                [_create_rgb(x, y, red, green, blue, shown.astype("float32"))]
            )

        legend = self.legend
        if legend is not None and legend.class_map:
            # Classes take their legend's colours, as `.gs.plot` draws them;
            # a pixel no class names is transparent.
            class_ids = stamp_attrs(sampled[self.band], legend)
            red, green, blue = class_ids.gs.colorize().values
            shown = np.isfinite(red).astype("float32")
            red, green, blue = (
                np.nan_to_num(channel) for channel in (red, green, blue)
            )
            return hv.Overlay([_create_rgb(x, y, red, green, blue, shown)])

        # A continuous band's values, which the colormap colours
        values = sampled[self.band].values
        # A missing observation has no range for HoloViews to infer.
        image = (x, y, values) if np.isfinite(values).any() else []
        return hv.Overlay(
            [gv.Image(image, crs=gv.tile_sources.OSM.crs, vdims=[self.band])]
        )

    def draw(self, view: GeoBox | None) -> hv.Overlay:
        """Return the view's pixels in the layer's contrast and style.

        Pixels are read again only past the cache, and stretched again only
        when they or the contrast change. None draws the whole raster.
        """
        if view is None:
            box = self.bbox
            view = create_view(
                (box.left, box.right), (box.bottom, box.top), DEFAULT_VIEW_SHAPE
            )

        pixels = self.read_view_pixels(view)
        # The same pixels draw the same element, which the map does not resend.
        if pixels is not self._drawn_pixels:
            self._drawn_image = self._draw_pixels(pixels)
            self._drawn_pixels = pixels

        contrasted = self._stretch(
            self._drawn_image, self.clim, self.stretch_percentiles
        )
        return self._style(contrasted)

    def _get_rgb_limits(self, stretch):
        """Fit each channel to a cached scene overview, independent of the view."""
        selection = (self.rgb, self.time, tuple(self.axis_positions.items()))
        if self._scene_grid is not None:
            # The displayed image already covers the whole scene.
            assert self._drawn_pixels is not None
            self._overview = self._drawn_pixels
        elif self._overview is None or self._overview_selection != selection:
            grid = self.data.gs.geobox
            target = GeoBox.from_bbox(
                grid.boundingbox,
                shape=(min(OVERVIEW_SIZE, grid.height), min(OVERVIEW_SIZE, grid.width)),
                tight=True,
            )
            self._overview = self._read_pixels(target)
            self._overview_selection = selection

        assert self.rgb is not None
        limits = []
        for name in self.rgb:
            limits.append(_fit_limits(self._overview[name].values, stretch))
        return limits

    def _stretch(self, plot, clim, percentiles):
        """Apply the contrast: per channel for a composite, a colormap range for a band.

        The last result is reused while the pixels and contrast are unchanged.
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
            plot = self._stretch_composite(element, clim, percentiles)
        elif not (self.legend and self.legend.class_map):
            # A band's range comes from the view's pixels; classes need none.
            values = element.dimension_values(element.vdims[0], flat=False)
            self.fitted_clim = self._fit_band_limits(values, percentiles)

        self._contrasted_image = cast(
            "hv.Overlay",
            plot.opts(hv.opts.Image(clim=clim or self.fitted_clim, backend="bokeh")),
        )
        self._contrast_key = (data, clim, percentiles)
        return self._contrasted_image

    def _fit_band_limits(self, values, percentiles):
        """Fit contrast to the visible pixels of a continuous band."""
        return _fit_limits(values, percentiles)

    def _stretch_composite(self, element, clim, stretch):
        """Stretch each channel of a composite onto [0, 1], by `clim` or the overview."""
        channels = np.stack(
            [element.dimension_values(dim, flat=False) for dim in element.vdims[:3]]
        )
        if not channels.size:
            return hv.Overlay([element])

        limits = [clim] * 3 if clim is not None else self._get_rgb_limits(stretch)
        self.fitted_clim = (
            min(low for low, _ in limits),
            max(high for _, high in limits),
        )

        pixels = np.empty_like(channels, dtype="float32")
        for position, channel_limits in enumerate(limits):
            pixels[position] = stretch_channels(channels[position], channel_limits)

        x = element.dimension_values(element.kdims[0], expanded=False)
        y = element.dimension_values(element.kdims[1], expanded=False)
        shown = element.dimension_values("A", flat=False)
        return hv.Overlay([element.clone((x, y, *pixels, shown))])

    def _style(self, plot: hv.Overlay) -> hv.Overlay:
        styled = plot.opts(
            hv.opts.Image(
                alpha=self.alpha,
                visible=self.visible,
                cmap=self.cmap,
                # Name the value only: the map's x and y are Web Mercator metres.
                tools=["hover"],
                hover_tooltips=[(self.band, "@image")],
                backend="bokeh",
            ),
            hv.opts.RGB(alpha=self.alpha, visible=self.visible, backend="bokeh"),
        )
        return cast("hv.Overlay", styled)

    def get_info(self):
        """Return the source grid and band metadata without computing pixels."""
        grid = self.data.gs.geobox
        return {
            "CRS": self.data.gs.crs_name,
            "Size": f"{grid.width} × {grid.height}",
            "Bands": self.bands,
            "RGB": self.rgb,
            "Attributes": dict(self.data.attrs),
            "Variables": {name: dict(self.data[name].attrs) for name in self.bands},
        }
