"""Static raster figures: one band through a colormap or its classes, or a composite."""

from __future__ import annotations

from textwrap import fill
from typing import TYPE_CHECKING, cast

import holoviews as hv
import numpy as np
import xarray as xr
from matplotlib.colors import to_hex, to_rgba

from geosave.geodata.conventions import (
    BAND_DIMENSION,
    TIME_COORDINATE,
)
from geosave.geodata.viz.contrast import DEFAULT_CMAP, stretch_channels

if TYPE_CHECKING:
    import geosave.geodata.raster.attrs as attrs
    from collections.abc import Callable, Hashable, Sequence

    from matplotlib.collections import PathCollection
    from holoviews.plotting.mpl.element import ElementPlot, OverlayPlot

# Percent of matplotlib's default figure size a panel draws at.
FIGURE_SIZE = 150

# Projected coordinates are long, so few ticks fit; they print whole, without
# an offset such as `1e6` above the axis.
AXIS_OPTIONS = {
    "xticks": 4,
    "yticks": 4,
    "xformatter": "%d",
    "yformatter": "%d",
}


def draw_raster(
    raster: xr.Dataset,
    band: str | None = None,
    *,
    rgb: tuple[str, str, str] | None = None,
    cmap: str | Sequence[str] | None = None,
    clim: tuple[float, float] | None = None,
    nodata_color: str = "black",
    cols: int = 4,
    title: str | None = None,
    xlabel: str | None = None,
    show_location: bool = True,
) -> hv.Element | hv.Layout:
    """Draw one band of a raster, or a composite of three.

    A band draws through `cmap`, or its legend's class colours named beside the
    map; a composite draws red, green, blue stretched by `clim`. Values draw as
    stored, nodata included. Naming neither draws the sole variable, else the
    composite `rgb` records.

    Args:
        raster: Raster spanning the spatial pair and, optionally, `time`.
        band: Variable to draw.
        rgb: Variables drawn red, green and blue.
        cmap: Colormap of a band. Refused for classes and composites.
        clim: Colour limits of a band, or a composite's stretch. Refused for
            classes.
        nodata_color: Colour name or hex code for declared nodata pixels
            and their legend entry in a class map. Defaults to black.
        cols: Columns a `time` axis lays panels into. Ignored otherwise.
        title: Panel title above the axes. None suppresses the title.
        xlabel: Caption below the timestamp. Any string replaces the
            automatic location caption and skips the lookup.
        show_location: Show the WGS84 centroid and, when available,
            its place name from OpenStreetMap Nominatim. Set to False
            to skip the lookup and hide the location.

    Returns:
        Image, RGB, or RGB with a legend over the raster's grid; or a Layout
        of one panel per `time` value, `cols` wide.

    Raises:
        KeyError: A named variable is absent.
        ValueError: Both `band` and `rgb` are named, neither is while the
            raster carries several variables and records no composite, `cmap`
            accompanies classes or a composite, `clim` accompanies classes, or
            a composite's pixels are all nan or flat.

    Examples:
        >>> draw_raster(ds, "ndvi", cmap="YlGn")
        >>> draw_raster(ds, rgb=("B08", "B04", "B03"), clim=(0.0, 0.3))
    """
    band_name, rgb = _choose_variables(raster, band, rgb)

    y, x = cast("tuple[str, str]", raster.gs.spatial_dims)
    flags = None if band_name is None else raster[band_name].gs.flags
    has_classes = flags is not None and bool(flags.class_map)

    # A band without classes draws through its colormap
    if band_name is not None and not has_classes:
        values = raster[band_name]
        plot = _draw_dates(
            values,
            lambda frame: frame.hvplot.image(
                x=x,
                y=y,
                cmap=cmap or DEFAULT_CMAP,
                clim=clim,
                colorbar=True,
                data_aspect=1,
                title="",
            ).opts(**AXIS_OPTIONS, backend="matplotlib"),
        )
        return _add_captions(
            plot,
            raster,
            cols=cols,
            title=title,
            xlabel=xlabel,
            show_location=show_location,
        )

    # Classes and composites carry colour, not a quantity a colormap reads
    if cmap is not None:
        raise ValueError(
            "classes and composites draw their own colours, not a quantity; drop cmap"
        )
    if has_classes and clim is not None:
        raise ValueError(
            "the band lists classes, so clim cannot apply; its palette is "
            "its CFFlags.color_hints"
        )

    # Classes take their legend's colours; a composite stretches once for every date
    if band_name is not None:
        values = raster[band_name]
        channels = values.gs.colorize()
        nodata = values.gs.nodata
        if nodata is not None:
            nodata_color = to_hex(nodata_color)
            rgb_fill = xr.DataArray(
                np.array(to_rgba(nodata_color)[:3], dtype="float32"),
                dims=BAND_DIMENSION,
            )
            missing = values.isnull() if np.isnan(nodata) else values == nodata
            channels = channels.where(~missing, rgb_fill)
    else:
        channels = stretch_channels(
            raster[list(cast("tuple", rgb))].gs.to_array(), clim
        )
    plot = _draw_dates(
        channels,
        lambda frame: frame.hvplot.rgb(
            x=x, y=y, bands=BAND_DIMENSION, data_aspect=1, title=""
        ).opts(**AXIS_OPTIONS, backend="matplotlib"),
    )
    if band_name is not None:
        plot = plot * _draw_swatches(raster[band_name], nodata_color)
        plot.opts(hv.opts.Overlay(legend_position="right", backend="matplotlib"))
    return _add_captions(
        plot, raster, cols=cols, title=title, xlabel=xlabel, show_location=show_location
    )


def _choose_variables(
    raster: xr.Dataset, band: Hashable | None, rgb: tuple[str, str, str] | None
) -> tuple[Hashable | None, tuple[str, str, str] | None]:
    """Return the band or composite to draw: the one named, the sole variable, or the recorded composite.

    Raises:
        KeyError: A named variable is absent.
        ValueError: Both are named, or neither while the raster carries several
            variables and records no composite.
    """
    if band is not None and rgb is not None:
        raise ValueError("name a band or a composite, not both")

    if band is None and rgb is None:
        variable_names = list(raster.data_vars)
        if len(variable_names) == 1:
            band = variable_names[0]
        else:
            rgb = raster.gs.rgb

        if band is None and rgb is None:
            raise ValueError(
                f"this raster holds {variable_names} and records no composite; name "
                f"one band, ds.gs.plot('ndvi'), or a composite, "
                f"ds.gs.plot(rgb=('B04', 'B03', 'B02')), or record one with "
                f"ds.gs.write_rgb('B04', 'B03', 'B02')"
            )

    drawn = [band] if band is not None else list(cast("tuple", rgb))
    missing = [name for name in drawn if name not in raster.data_vars]
    if missing:
        raise KeyError(
            f"{missing} are not data variables of this raster; it carries "
            f"{list(raster.data_vars)}"
        )

    return band, rgb


def _draw_dates(
    array: xr.DataArray, draw: Callable[[xr.DataArray], hv.Element]
) -> hv.Element | hv.HoloMap:
    """Draw an array once, or once per date in a HoloMap keyed by `time`."""
    if TIME_COORDINATE not in array.dims:
        return draw(array)
    return hv.HoloMap(
        {
            time: draw(array.sel({TIME_COORDINATE: time}))
            for time in array[TIME_COORDINATE].values
        },
        kdims=[TIME_COORDINATE],
    )


def _draw_swatches(band: xr.DataArray, nodata_color: str) -> hv.Overlay:
    """Return a legend entry per class: its name beside a square of its colour."""
    flags = cast("attrs.CFFlags", band.gs.flags)
    color_map = cast("dict[int, str]", band.gs.color_map)
    # A point off the axes carries each entry. Outline pale squares.
    nodata = band.gs.nodata
    swatches = [
        (name, nodata_color if class_id == nodata else color_map[class_id])
        for class_id, name in (flags.class_map or {}).items()
    ]
    if nodata is not None and nodata not in color_map:
        swatches.append(("nodata", nodata_color))

    return hv.Overlay(
        [
            hv.Points([(np.nan, np.nan)], label=name).opts(
                color=color,
                edgecolors="#666666",
                marker="s",
                s=80,
                backend="matplotlib",
            )
            for name, color in swatches
        ]
    )


def _share_legend(plot: OverlayPlot, element: hv.Overlay) -> None:
    """Move class swatches into one figure legend, including composed plots."""
    figure = plot.handles["fig"]
    legend = plot.handles["axis"].get_legend()
    if legend is None:
        return

    # One entry per name and colour, from this panel's legend and any shared one
    legends = [item for item in figure.legends if item.get_gid() == "geosave_classes"]
    entries: dict[tuple[str, tuple[float, ...]], PathCollection] = {}
    for item in [*legends, legend]:
        for handle, text in zip(item.legend_handles, item.get_texts(), strict=True):
            swatch = cast("PathCollection", handle)
            color = tuple(np.asarray(swatch.get_facecolor())[0])
            entries[(text.get_text(), color)] = swatch
        item.set_visible(False)
        item.remove()

    # Figure coordinates keep the legend beyond every panel, including layouts
    # assembled by the caller with `+`. HoloViews includes it in tight exports.
    shared = figure.legend(
        list(entries.values()),
        [name for name, color in entries],
        **{
            "prop": legend.prop,
            "ncols": plot.legend_cols or 1,
            **plot.legend_opts,
            "loc": "center left",
            "bbox_to_anchor": (1, 0.5),
            "bbox_transform": figure.transFigure,
        },
    )
    shared.set_gid("geosave_classes")
    plot.handles["bbox_extra_artists"].remove(legend)
    plot.handles["bbox_extra_artists"].append(shared)


def _space_caption(plot: ElementPlot, element: hv.Element) -> None:
    """Separate the caption from the tick labels and space its lines."""
    axis = plot.handles["axis"].xaxis
    axis.labelpad = 10
    axis.label.set_linespacing(1.4)
    axis.label.set_fontsize(10)


def _add_captions(
    plot: hv.Element | hv.HoloMap,
    raster: xr.Dataset,
    *,
    cols: int,
    title: str | None,
    xlabel: str | None,
    show_location: bool,
) -> hv.Element | hv.Layout:
    """Put panel metadata below the axes and caller titles above them."""

    place_name = None
    centroid = None
    if show_location and xlabel is None and raster.gs.crs is not None:
        region = raster.gs.region
        longitude, latitude = region.lonlat
        centroid = (
            f"{abs(latitude):.4f}°{'S' if latitude < 0 else 'N'}  "
            f"{abs(longitude):.4f}°{'W' if longitude < 0 else 'E'}"
        )
        place = region.locate()
        place_name = "Place unavailable"
        if place is not None:
            fields = place.to_dict()
            locality = (fields["address"] or "").partition(",")[0]
            parts = (locality, fields["state/province"], place.country)
            name = ", ".join(dict.fromkeys(part for part in parts if part))
            if name:
                place_name = fill(name, width=42, break_long_words=False)

    def add_caption(panel: hv.Element, time_label: str | None) -> hv.Element:
        caption_lines = []
        if place_name:
            caption_lines.append(place_name)
        if time_label or centroid:
            caption_lines.append("   ·   ".join(filter(None, (time_label, centroid))))
        if xlabel:
            caption_lines.append(xlabel)
        options: dict[str, object] = {
            "show_title": title is not None,
            "fig_size": FIGURE_SIZE,
            "hooks": [_space_caption, _share_legend]
            if isinstance(panel, hv.Overlay)
            else [_space_caption],
        }
        if title is not None:
            options["title"] = title
        if caption_lines:
            options["xlabel"] = "\n".join(caption_lines)
        return cast("hv.Element", panel.opts(**options, backend="matplotlib"))

    if isinstance(plot, hv.HoloMap):
        layout = plot.layout([TIME_COORDINATE])
        time_dimension = layout.kdims[0]
        # A flat Layout composes with `+`; an NdLayout cannot nest in one.
        panels = [
            add_caption(panel, str(time_dimension.pprint_value(time_label)))
            for time_label, panel in layout.items()
        ]
        return hv.Layout(panels).cols(cols)

    time_label = None
    if TIME_COORDINATE in raster.coords and raster[TIME_COORDINATE].ndim == 0:
        time_label = str(
            hv.Dimension(TIME_COORDINATE).pprint_value(raster[TIME_COORDINATE].values)
        )
    return add_caption(plot, time_label)
