"""Plan observations from Item metadata and mosaic their source pixels lazily."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr
from odc.geo.geobox import geobox_union_conservative

from geosave.geodata.vector.utils.time import parse_timespans


@dataclass(frozen=True)
class Observation:
    """One pass or prediction period. Rows follow source priority."""

    start: pd.Timestamp
    end: pd.Timestamp
    rows: tuple[int, ...]
    key: str = ""

    @property
    def label(self) -> str:
        start = str(np.datetime_as_string(self.start.to_datetime64(), unit="auto"))
        if self.start == self.end:
            return start.replace("T", " ")
        end = str(np.datetime_as_string(self.end.to_datetime64(), unit="auto"))
        return f"{start} – {end}".replace("T", " ")


def plan_observations(selected: pd.DataFrame, by: str | None) -> list[Observation]:
    """Group equal periods, or same-day instants sharing an explicit pass ID."""
    starts, ends = parse_timespans(selected)
    if starts.isna().any() or ends.isna().any() or (starts > ends).any():
        raise ValueError("Every Item needs an acquisition time or a valid period.")

    groups = {}
    for row in selected.index:
        start, end = starts.at[row], ends.at[row]
        key = str(selected.at[row, by]) if by else ""
        if by and start == end:
            identity = (start.date(), key)
        else:
            identity = (start, end, key)
        groups.setdefault(identity, []).append(row)

    observations = []
    for positions in groups.values():
        key = str(selected.at[positions[0], by]) if by else ""
        observations.append(
            Observation(
                starts.loc[positions].min(),
                ends.loc[positions].max(),
                tuple(positions),
                key,
            )
        )
    observations.sort(key=lambda obs: obs.start)
    if len({obs.start for obs in observations}) != len(observations):
        raise ValueError(
            "Separate observations share a start time. Refine the selection."
        )
    return observations


def calendar_buckets(
    observations: list[Observation], frames: xr.Dataset
) -> list[Observation]:
    """Collect sources chronologically within the composite's half-open UTC bounds."""
    buckets = []
    position = 0
    for start, end in zip(
        pd.DatetimeIndex(frames.start_datetime.values),
        pd.DatetimeIndex(frames.end_datetime.values),
        strict=True,
    ):
        rows = []
        while position < len(observations) and observations[position].start < end:
            rows.extend(observations[position].rows)
            position += 1
        buckets.append(Observation(start, end, tuple(rows)))
    return buckets


def align_tiles(tiles: dict[int, xr.Dataset]) -> dict[int, xr.Dataset]:
    """Pad decoded source tiles to one native grid without resampling."""
    first = next(iter(tiles.values()))
    grid = first.gs.geobox
    if not grid.axis_aligned or grid.resolution.y >= 0 or grid.resolution.x <= 0:
        raise ValueError("Groups require north-up source pixels.")

    for tile in tiles.values():
        if (
            tile.data_vars.keys() != first.data_vars.keys()
            or tile.gs.rgb != first.gs.rgb
        ):
            raise ValueError("Choose Items with the same bands and RGB channels.")
        for name, band in tile.data_vars.items():
            if band.dims != first.gs.spatial_dims:
                raise ValueError("Each Item must have one spatial plane per band.")
            if band.attrs.get("units") != first[name].attrs.get("units"):
                raise ValueError(f"Units differ for {name}. Convert to one unit first.")
            if band.gs.flags != first[name].gs.flags:
                raise ValueError(f"Class definitions differ for {name}.")

    try:
        grid = geobox_union_conservative([tile.gs.geobox for tile in tiles.values()])
    except ValueError as error:
        raise ValueError(
            "The tiles need matching CRS, pixel size and aligned pixel edges. "
            "Reproject them to one grid before grouping."
        ) from error

    aligned = {}
    for row, tile in tiles.items():
        valid = tile.where(np.isfinite(tile))
        aligned[row] = valid.gs.crop_to_grid(grid, constant_value=np.nan)
    return aligned


def mosaic_observations(
    observations: list[Observation],
    tiles: dict[int, xr.Dataset],
    excluded: list[int],
) -> xr.Dataset:
    """Take the first valid pixel per band in catalog order, keeping empty dates."""
    mosaics: list[xr.Dataset] = []
    for obs in observations:
        mosaic = None
        for row in obs.rows:
            if row in excluded:
                continue
            tile = tiles[row]
            mosaic = tile if mosaic is None else mosaic.fillna(tile)
        if mosaic is None:
            mosaic = xr.full_like(tiles[obs.rows[0]], np.nan)
        mosaics.append(mosaic)

    times = pd.DatetimeIndex([obs.start for obs in observations], name="time")
    return xr.concat(mosaics, dim=times, join="exact")
