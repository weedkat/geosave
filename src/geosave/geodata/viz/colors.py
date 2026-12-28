"""Class colours for static plots, legends and Explorer."""

from __future__ import annotations

from collections.abc import Iterable
from typing import cast

import numpy as np
import xarray as xr

from geosave.geodata.conventions import BAND_DIMENSION


def display_colors(array: xr.DataArray) -> dict[int, str]:
    """Resolve the same palette for class pixels, swatches and charts."""
    if (classes := array.gs.class_map) is None:
        raise ValueError(
            "the variable lists no classes to colour. Set band.gs.class_map first."
        )

    colors = array.gs.color_map or {}
    if len(colors) == len(classes):
        return colors

    return _default_color_map(classes) | colors


def colorize(array: xr.DataArray, dim: str = BAND_DIMENSION) -> xr.DataArray:
    """Convert class IDs to three display channels, leaving unknown pixels blank."""
    spatial = cast("tuple[str, str]", array.odc.spatial_dims)

    color_map = display_colors(array)
    class_values = np.array(sorted(color_map))
    palette = np.empty((len(class_values), 3), dtype="float32")
    for row, class_id in enumerate(class_values):
        palette[row] = tuple(bytes.fromhex(color_map[class_id][1:]))
    palette /= 255.0

    def look_up(class_ids: np.ndarray) -> np.ndarray:
        named = np.isin(class_ids, class_values)
        rows = np.where(named, np.searchsorted(class_values, class_ids), 0)
        return np.where(named[..., None], palette[rows], np.float32(np.nan))

    channels = xr.apply_ufunc(
        look_up,
        array,
        output_core_dims=[[dim]],
        dask="parallelized",
        output_dtypes=[np.float32],
        dask_gufunc_kwargs={"output_sizes": {dim: 3}},
        keep_attrs=True,
    )

    # Keep the CRS and other coordinate attrs, retiring the class band's attrs.
    return (
        channels.drop_attrs(deep=False)
        .assign_coords({dim: ["red", "green", "blue"]})
        .transpose(..., dim, *spatial)
        .rename(None)
    )


def _default_color_map(class_ids: Iterable[int]) -> dict[int, str]:
    """Assign adjacent colours even when class IDs are sparse."""
    from colorcet import glasbey_dark

    return {
        class_id: glasbey_dark[index % len(glasbey_dark)].upper()
        for index, class_id in enumerate(class_ids)
    }
