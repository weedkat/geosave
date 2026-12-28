"""Plan one raster group per collection in an Explorer catalog."""

from __future__ import annotations

from collections.abc import Iterator
from functools import cache
from typing import cast

import geopandas as gpd
import pandas as pd
import pystac
import xarray as xr
from odc.geo.geobox import GeoBox

from .group import RasterGroup
from .observations import align_tiles, plan_observations
from .raster import RasterLayer

# Relative orbit numbers alone do not identify passes.
PASS_COLUMNS = ("pass_id", "sat:absolute_orbit", "s2:datatake_id", "datatake_id")

# GDAL stores overviews in 512-pixel tiles. Larger chunks download the
# neighbours of every tile a view touches, again for each part it reads.
NATIVE_CHUNK_SIZE = 1024
OVERVIEW_CHUNK_SIZE = 512


def pass_column(frame: pd.DataFrame) -> str | None:
    """Choose an explicit pass key only when all selected Items declare it."""
    for key in PASS_COLUMNS:
        if key in frame and bool(frame[key].notna().all()):
            return key
    return None


def iter_collections(frame: gpd.GeoDataFrame) -> Iterator[gpd.GeoDataFrame]:
    """Keep each collection's original row positions, including unassigned Items."""
    if "collection" in frame:
        for _, part in frame.groupby("collection", dropna=False, sort=False):
            yield cast(gpd.GeoDataFrame, part)
    elif len(frame):
        yield frame


def collection_id(frame: pd.DataFrame) -> str | None:
    """Use the STAC ID for grouping, even when two collections share a title."""
    key = frame.iloc[0].get("collection")
    return str(key) if pd.notna(key) else None


def collection_name(frame: gpd.GeoDataFrame, catalog: str, raster: xr.Dataset) -> str:
    """Prefer a STAC title, ID or named table over a generic display label."""
    key = collection_id(frame)
    if key is not None:
        collection = frame.stac.collections.get(key)
        if collection and collection.title:
            return collection.title
        return key
    if catalog != "Items":
        return catalog
    if any("flag_meanings" in band.attrs for band in raster.data_vars.values()):
        return "Classification"
    return "Raster"


def open_item(item: pystac.Item, grid: GeoBox, *, chunk_size: int) -> xr.Dataset:
    """Open one Item's bands lazily on a grid, naming its RGB composite."""
    from geosave.geodata.stac.load import load_dataset

    raster = load_dataset(
        [item], geobox=grid, chunks={dim: chunk_size for dim in grid.dimensions}
    )
    raster = raster[list(raster.gs.spatial_vars)]

    rgb = {}
    for name, band in raster.data_vars.items():
        color = band.gs.common_name
        if color in ("red", "green", "blue"):
            rgb.setdefault(color, name)
    if len(rgb) == 3:
        raster.gs.rgb = (rgb["red"], rgb["green"], rgb["blue"])
    return raster


def coarsen_grid(grid: GeoBox, group: GeoBox, shrink: int) -> GeoBox:
    """Return the part of the group's coarser grid that one tile covers.

    Tiles rarely start at a multiple of `shrink`, so coarsening each on its own
    would misalign them. Rounding keeps the pixels whose centre has data.
    Others would read as 0 when an Item declares no nodata.
    """
    coarse = group.zoom_out(shrink)
    window = []
    for native, size in zip(group.overlap_roi(grid), coarse.shape, strict=True):
        start = min(round(native.start / shrink), size - 1)
        stop = max(round(native.stop / shrink), start + 1)
        window.append(slice(start, stop))
    return coarse[tuple(window)]


def open_collection(frame: gpd.GeoDataFrame, catalog: str) -> RasterLayer:
    """Open the selected Items on their native grids in original catalog order."""
    import odc.stac

    sources = cast(gpd.GeoDataFrame, frame.sort_index())
    by = pass_column(sources)
    observations = plan_observations(sources, by)
    items = dict(zip(sources.index, sources.stac.to_items(), strict=True))

    native = {}
    for (row, item), parsed in zip(
        items.items(), odc.stac.parse_items(items.values()), strict=True
    ):
        grids = list(parsed.geoboxes())
        if not grids:
            raise ValueError(f"No raster grid for {item.id}.")
        grid = grids[0]
        # An individual multi-resolution Item is a display preview on its
        # finest grid. Never use resampled bands for a native-grid analysis.
        if len(grids) > 1:
            if len(sources) > 1:
                raise ValueError(
                    "Each grouped Item needs one native grid for all bands."
                )
            raster = open_item(item, grid, chunk_size=NATIVE_CHUNK_SIZE)
            return RasterLayer(
                raster,
                name=collection_name(sources, catalog, raster),
                open_coarser=lambda shrink: open_item(
                    item, grid.zoom_out(shrink), chunk_size=OVERVIEW_CHUNK_SIZE
                ),
            )
        native[row] = grid

    # Copies of the group and its other intervals reuse the opened tiles.
    @cache
    def open_tiles(shrink: int) -> dict[int, xr.Dataset]:
        grids = native
        chunk_size = NATIVE_CHUNK_SIZE
        if shrink > 1:
            chunk_size = OVERVIEW_CHUNK_SIZE
            group = next(iter(open_tiles(1).values())).gs.geobox
            grids = {
                row: coarsen_grid(grid, group, shrink) for row, grid in native.items()
            }

        tiles = {}
        for row, item in items.items():
            raster = open_item(item, grids[row], chunk_size=chunk_size)
            decoded = raster.gs.mask_and_scale()
            # The group supplies its own time index. Keep the other observation coordinates.
            tiles[row] = decoded.isel(time=0).drop_vars("time")
        return align_tiles(tiles)

    return RasterGroup(
        collection_name(sources, catalog, next(iter(open_tiles(1).values()))),
        catalog=catalog,
        by=by,
        observations=observations,
        sources=sources,
        open_tiles=open_tiles,
        excluded=[],
    )


def preserve_settings(previous: RasterGroup, group: RasterGroup) -> None:
    """Carry valid choices across a change in the collection's selected rows."""
    excluded = set(previous.excluded).intersection(group.sources.index)
    group.param.update(
        name=previous.name,
        excluded=sorted(excluded),
        freq=previous.freq,
        method=previous.method
        if previous.method in group.param.method.objects
        else group.method,
        clip=previous.clip,
        visible=previous.visible,
        cmap=previous.cmap,
        alpha=previous.alpha,
        stretch_percentiles=previous.stretch_percentiles,
    )
    if previous.band in group.param.band.objects:
        group.band = previous.band
        group.clim = previous.clim
    if previous.time in group.times:
        group.time = previous.time
    elif previous.freq is None:
        # An earlier tile in the same pass can shift its start timestamp.
        for row in previous.observation.rows:
            if row in group.sources.index:
                group.show_source(row)
                break
