"""Commit one raster layer per collection after a catalog selection opens."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from functools import partial

import geopandas as gpd
import panel as pn
import param

from .layers.catalog_groups import (
    collection_id,
    iter_collections,
    open_collection,
    preserve_settings,
)
from .layers.group import RasterGroup
from .layers.raster import RasterLayer


@dataclass(frozen=True)
class OpenCollection:
    """One committed set of Items, including single-Item display previews."""

    rows: frozenset[int]
    layer: RasterLayer


class Catalog(param.Parameterized):
    """Keep the last successful selection visible while new Items open."""

    groups = param.Dict(default={})
    error = param.String(default="")

    def __init__(self, frame: gpd.GeoDataFrame, label: str):
        super().__init__()
        self.frame = frame
        self.label = label
        # Preserve check order across collections for rollback and session copies.
        self.rows: tuple[int, ...] = ()
        self._generation = 0

    def copy_from(self, source: Catalog) -> None:
        """Copy committed layers with independent settings and no pixel reads."""
        self.rows = source.rows
        self.groups = {
            key: OpenCollection(group.rows, group.layer.copy())
            for key, group in source.groups.items()
        }

    def open_rows(self, selection: list[int]) -> None:
        """Request the checked Items and supersede any pending metadata read."""
        self._generation += 1
        rows = tuple(selection)
        if rows == self.rows:
            return
        self.error = ""
        if not rows:
            self.rows = ()
            self.groups = {}
            return
        pn.state.execute(partial(self._load, rows, self._generation))

    def _open_groups(self, rows: tuple[int, ...]) -> dict[str | None, OpenCollection]:
        groups = {}
        for frame in iter_collections(self.frame.iloc[list(rows)]):
            key = collection_id(frame)
            members = frozenset(frame.index)
            group = self.groups.get(key)
            if group is None or group.rows != members:
                group = OpenCollection(members, open_collection(frame, self.label))
            groups[key] = group
        return groups

    async def _load(self, rows: tuple[int, ...], generation: int) -> None:
        if generation != self._generation:
            return
        try:
            groups = await asyncio.to_thread(self._open_groups, rows)
        except (OSError, ValueError, KeyError, TypeError, NotImplementedError) as exc:
            pn.state.execute(partial(self._fail, generation, str(exc)), schedule=True)
            return

        # The user may have edited the group while metadata was loading. Apply
        # those edits under the same document lock as the workspace update.
        def commit():
            if generation != self._generation:
                return
            for key, group in groups.items():
                previous = self.groups.get(key)
                if previous is None or previous is group:
                    continue
                if isinstance(previous.layer, RasterGroup) and isinstance(
                    group.layer, RasterGroup
                ):
                    preserve_settings(previous.layer, group.layer)
            self.rows = rows
            self.groups = groups

        pn.state.execute(commit, schedule=True)

    def _fail(self, generation: int, message: str) -> None:
        if generation == self._generation:
            self.error = message

    def release(self) -> None:
        """Discard any result that arrives after the table closes."""
        self._generation += 1
