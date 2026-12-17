"""Plan one raster group per collection in an Explorer catalog."""

from __future__ import annotations

from collections.abc import Iterator
from typing import cast

import geopandas as gpd
import pandas as pd
import xarray as xr

from .group import RasterGroup
from .observations import align_tiles, plan_observations
from .raster import RasterLayer

# Relative orbit numbers alone do not identify passes.
PASS_COLUMNS = ("pass_id", "sat:absolute_orbit", "s2:datatake_id", "datatake_id")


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
    if any(band.gs.flags for band in raster.data_vars.values()):
        return "Classification"
    return "Raster"


def open_collection(frame: gpd.GeoDataFrame, catalog: str) -> RasterLayer:
    """Open the selected Items on their native grids in original catalog order."""
    import odc.stac

    from geosave.geodata.products.stac.load import load_dataset

    sources = cast(gpd.GeoDataFrame, frame.sort_index())
    by = pass_column(sources)
    observations = plan_observations(sources, by)
    items = sources.stac.to_items()
    tiles = {}
    for row, item, parsed in zip(
        sources.index, items, odc.stac.parse_items(items), strict=True
    ):
        grids = list(parsed.geoboxes())
        if not grids:
            raise ValueError(f"No raster grid for {item.id}.")
        # An individual multi-resolution Item is a display preview on its
        # finest grid. Never use resampled bands for a native-grid analysis.
        if len(grids) > 1 and len(sources) > 1:
            raise ValueError("Each grouped Item needs one native grid for all bands.")
        grid = grids[0]
        raster = load_dataset(
            [item],
            geobox=grid,
            chunks={dim: 1024 for dim in grid.dimensions},
            stamps=["raster", "classification", "rgb"]
            if len(grids) == 1
            else ["classification", "rgb"],
        )
        if len(grids) > 1:
            return RasterLayer(raster, name=collection_name(sources, catalog, raster))
        tiles[row] = raster.gs.mask_and_scale().isel(time=0, drop=True)

    return RasterGroup(
        collection_name(sources, catalog, next(iter(tiles.values()))),
        catalog=catalog,
        by=by,
        observations=observations,
        sources=sources,
        tiles=align_tiles(tiles),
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
