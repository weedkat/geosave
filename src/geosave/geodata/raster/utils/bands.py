"""Band metadata on a labelled raster stack."""

from collections.abc import Iterable, Mapping, Set
from typing import Any

import numpy as np
import xarray as xr

from geosave.geodata.conventions import BAND_DIMENSION


def assign_band_attrs(
    raster: xr.DataArray,
    band_attrs: Iterable[Mapping[str, Any]],
    *,
    dim: str = BAND_DIMENSION,
    shared: Set[str] = frozenset(),
) -> xr.DataArray:
    """Attach each band's own attrs as coordinates without replacing the grid or labels."""
    coords: dict[str, np.ndarray] = {}
    for index, fields in enumerate(band_attrs):
        for key, value in fields.items():
            if key in shared:
                continue

            if key not in coords:
                if key in raster.coords or key in raster.dims:
                    raise ValueError(
                        f"Band attribute {key!r} would replace a raster coordinate. "
                        "Rename the attribute before stacking."
                    )

                coords[key] = np.full(raster.sizes[dim], None, dtype=object)

            # xarray compares these object cells when concatenating dates.
            if key in ("flag_values", "flag_masks") and isinstance(value, np.ndarray):
                value = value.tolist()

            coords[key][index] = value

    return raster.assign_coords({key: (dim, values) for key, values in coords.items()})
