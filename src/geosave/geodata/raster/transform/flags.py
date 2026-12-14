"""Replace the flag values of one categorical band."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import xarray as xr

from geosave.geodata.raster.attrs import CFPacking


def remap_flags(
    band: xr.DataArray, mapping: Mapping[int, int], *, nodata: int | None = None
) -> xr.DataArray:
    """Replace every flag value by its mapped value, block by block."""
    old_values = np.array(sorted(mapping))
    new_values = np.array([mapping[value] for value in old_values], dtype=band.dtype)

    # A module-level function with its values as arguments, so the lazy result pickles into DataLoader workers.
    remapped = xr.apply_ufunc(
        look_up_flags,
        band,
        kwargs={
            "old_values": old_values,
            "new_values": new_values,
            "old_nodata": band.gs.nodata,
            "nodata": nodata,
        },
        dask="parallelized",
        output_dtypes=[band.dtype],
        keep_attrs=True,
    )

    # The source legend and validity bounds describe the old codes.
    remapped = remapped.gs.write_flags(None)
    remapped = remapped.gs.write_packing(CFPacking(fill_value=nodata))

    return remapped


def look_up_flags(
    values: np.ndarray,
    *,
    old_values: np.ndarray,
    new_values: np.ndarray,
    old_nodata: int | float | None,
    nodata: int | None,
) -> np.ndarray:
    """Return each value's new value, as `remap_flags` maps them.

    Raises:
        ValueError: A value is neither listed nor the old nodata.
    """
    positions = np.searchsorted(old_values, values).clip(max=len(old_values) - 1)
    listed = old_values[positions] == values
    remapped = new_values[positions]

    if nodata is not None and old_nodata is not None:
        unobserved = values == old_nodata
        remapped[unobserved] = nodata
        listed |= unobserved

    if not listed.all():
        unlisted = np.unique(values[~listed]).tolist()
        raise ValueError(f"flag values {unlisted} are not listed in the mapping")

    return remapped
