"""Interpret stored raster values and preserve their meaning across operations."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import partial
from typing import Any

import numpy as np
import xarray as xr
from xarray.coding.common import lazy_elemwise_func, unpack_for_decoding
from xarray.conventions import decode_cf_variable
from xarray.core.dtypes import maybe_promote
from xarray.core.utils import dict_equiv, equivalent

from geosave.geodata.raster import attrs
from geosave.geodata.raster.attrs import CFPacking

VALIDITY_KEYS = ("valid_min", "valid_max", "valid_range")


def active_packing(band: xr.DataArray) -> CFPacking | None:
    """Read declarations that apply to the pixels currently in the array."""
    active = CFPacking.from_attrs(band.attrs)
    if active is None:
        return None

    # ODC repeats nodata as _FillValue in encoding, even on scaled bands.
    encoded = CFPacking.from_attrs(band.encoding)
    if encoded is not None:
        declared = active.to_attrs()
        for key, value in encoded.to_attrs().items():
            if key not in declared or not equivalent(value, declared[key]):
                raise ValueError(
                    f"{band.name!r} has conflicting packing in attrs and encoding. "
                    "Open stored pixels with mask_and_scale=False before decoding."
                )

    return active.for_dtype(band.dtype)


def storage_dtype(band: xr.DataArray) -> np.dtype:
    """Return the pixel dtype a writer will use, including explicit overrides."""
    return np.dtype(band.encoding.get("dtype", band.dtype))


def storage_flags(band: xr.DataArray) -> attrs.CFFlags | None:
    """Read class IDs and masks in the dtype the file and its STAC Item will state."""
    flags = band.gs.flags

    return flags.for_dtype(storage_dtype(band)) if flags is not None else None


def storage_packing(band: xr.DataArray) -> CFPacking | None:
    """Read the declaration for the dtype the writer will store."""
    dtype = storage_dtype(band)
    packing = active_packing(band)
    if packing is None:
        packing = CFPacking.from_attrs(band.encoding)
    elif dtype == band.dtype:
        return packing

    return packing.for_dtype(dtype) if packing is not None else None


def same_packing(first: CFPacking | None, other: CFPacking | None) -> bool:
    """Compare CF declarations including the precision xarray uses to decode."""
    left = first.to_attrs() if first is not None else {}
    right = other.to_attrs() if other is not None else {}

    # NumPy can round a Python float to float32 during the equality check.
    for key in ("scale_factor", "add_offset"):
        if key in left and key in right:
            if np.asarray(left[key]).dtype != np.asarray(right[key]).dtype:
                return False

    return dict_equiv(left, right)


def storage_encoding(band: xr.DataArray) -> dict[str, Any]:
    """Keep the pixel encoding that can follow a band onto a new grid or stack.

    Active packing stays in attrs. Only decoded values need the inverse
    conversion in encoding. Source paths and chunk shapes belong to the inputs.
    """
    encoding: dict[str, Any] = {"dtype": storage_dtype(band)}
    if not CFPacking.is_stated_in(band.attrs):
        packing = storage_packing(band)
        if packing is not None:
            encoding.update(packing.to_attrs())

    return encoding


def shared_encoding(bands: Iterable[xr.DataArray]) -> dict[str, Any] | None:
    """Return the common storage encoding of one or more bands, or None on conflict."""
    remaining = iter(bands)
    first = next(remaining)
    dtype = storage_dtype(first)
    packing = storage_packing(first)

    for band in remaining:
        if storage_dtype(band) != dtype or not same_packing(
            packing, storage_packing(band)
        ):
            return None

    return storage_encoding(first)


def declare_packing(band: xr.DataArray, packing: CFPacking | None) -> xr.DataArray:
    """Change a declaration without changing pixels or their representation."""
    dtype = storage_dtype(band)
    # Removing a decoded band's last fill can leave just the integer target.
    encoded = not CFPacking.is_stated_in(band.attrs) and (
        CFPacking.is_stated_in(band.encoding)
        or (band.dtype.kind == "f" and dtype.kind in "iu")
    )

    if packing is not None:
        packing = packing.for_dtype(dtype if encoded else band.dtype)

    return _write_declaration(band, packing, encoded=encoded)


def _write_declaration(
    band: xr.DataArray, packing: CFPacking | None, *, encoded: bool
) -> xr.DataArray:
    """Replace all spellings of one already typed declaration on a shallow copy."""
    result = attrs.clear_attrs(band, CFPacking)
    for key in CFPacking.KEYS:
        result.encoding.pop(key, None)

    if packing is not None:
        destination = result.encoding if encoded else result.attrs
        destination.update(packing.to_attrs())

    return result


def _map_pixels(
    band: xr.DataArray, operation: Callable, dtype: np.dtype
) -> xr.DataArray:
    """Apply a CF operation to each Dask block or indexed backend slice."""
    _, data, _, _ = unpack_for_decoding(band.variable)
    mapped = lazy_elemwise_func(data, operation, dtype)

    return band.copy(deep=False, data=mapped)


def _check_integer_pixels(values: np.ndarray) -> np.ndarray:
    """Refuse a lossy conversion only when a missing value is actually written."""
    if not np.isfinite(values).all():
        raise ValueError(
            "Missing pixels need an integer fill code. "
            "Choose an unused code with write_nodata() before writing."
        )

    return values


def prepare_for_storage(band: xr.DataArray) -> xr.DataArray:
    """Type flag metadata, restore bounds and choose one code for decoded NaNs."""
    flags = storage_flags(band)
    if flags is not None:
        band = attrs.stamp_attrs(band, flags)

    packing = storage_packing(band)
    dtype = storage_dtype(band)
    if (
        band.dtype.kind == "f"
        and dtype.kind in "iu"
        and (packing is None or packing.nodata is None)
    ):
        band = _map_pixels(band, _check_integer_pixels, band.dtype)

    if packing is None:
        return band

    if CFPacking.is_stated_in(band.attrs):
        return _write_declaration(band, packing, encoded=False)

    if isinstance(packing.missing_value, list) and packing.nodata is None:
        raise ValueError(
            f"{band.name!r} has several missing codes. "
            "Choose one with write_nodata() before writing."
        )

    stored = _write_declaration(band, packing, encoded=True)
    if packing.fill_value is not None:
        stored.encoding.pop("missing_value", None)
    elif isinstance(packing.missing_value, list):
        stored.encoding["missing_value"] = dtype.type(packing.nodata)

    for key in VALIDITY_KEYS:
        if key in stored.encoding:
            stored.attrs[key] = stored.encoding.pop(key)

    return stored


def interpret_stored_pixels(
    values: np.ndarray, packing: CFPacking
) -> tuple[np.ndarray, np.ndarray]:
    """Return unscaled values with their declared sign and a mask of valid pixels."""
    valid = ~np.isnan(values)
    if packing.fill_value is not None:
        valid &= values != packing.fill_value
    if packing.missing_value is not None:
        valid &= ~np.isin(values, packing.missing_value)

    interpreted = values
    if packing.unsigned == "true" and values.dtype.kind == "i":
        interpreted = values.astype(f"u{values.dtype.itemsize}")
    elif packing.unsigned == "false" and values.dtype.kind == "u":
        interpreted = values.astype(f"i{values.dtype.itemsize}")

    low, high = packing.valid_bounds
    if low is not None:
        valid &= interpreted >= low
    if high is not None:
        valid &= interpreted <= high

    return interpreted, valid


def _replace_invalid(
    values: np.ndarray, *, packing: CFPacking, fill: np.generic
) -> np.ndarray:
    """Keep the stored codes when replacing invalid pixels with a stored fill."""
    interpreted, valid = interpret_stored_pixels(values, packing)

    return np.where(valid, interpreted if np.isnan(fill) else values, fill)


def _mask_invalid(
    band: xr.DataArray, packing: CFPacking, code: int | float | None
) -> xr.DataArray:
    """Use a stored code where possible, promoting to NaN only when needed."""
    if code is None:
        dtype, fill = maybe_promote(band.dtype)
    else:
        dtype = band.dtype
        fill = dtype.type(code)

    replace = partial(_replace_invalid, packing=packing, fill=fill)

    return _map_pixels(band, replace, dtype)


def _prepare_for_decode(band: xr.DataArray) -> xr.DataArray:
    """Apply stored bounds and normalize aliases before xarray's CF coders run."""
    packing = band.gs.packing
    if packing is None:
        return band

    raw = _write_declaration(band, packing, encoded=False)
    if packing.valid_bounds == (None, None) and not (
        packing.unsigned and packing.missing_value is not None
    ):
        return raw

    # xarray reinterprets _FillValue with _Unsigned, but leaves additional
    # missing_value codes signed. Check those codes before the sign changes.
    keys = VALIDITY_KEYS
    code = packing.nodata
    if packing.unsigned:
        code = None
        keys = (*keys, "_Unsigned", "_FillValue", "missing_value")

    bounded = _mask_invalid(raw, packing, code)
    bounded.encoding.setdefault("dtype", raw.dtype)
    for key in keys:
        if key in bounded.attrs:
            bounded.encoding[key] = bounded.attrs.pop(key)

    return bounded


def decode_band(band: xr.DataArray) -> xr.DataArray:
    """Decode one band's pixels, leaving its coordinates alone."""
    raw = _prepare_for_decode(band)
    decoded = decode_cf_variable(
        band.name,
        raw.variable.copy(deep=False),
        concat_characters=False,
        decode_times=False,
    )

    result = xr.DataArray(decoded, coords=band.coords, name=band.name)
    result.encoding = decoded.encoding

    return result


def decode_pixels(raster: xr.Dataset, *, decode_coords: bool = False) -> xr.Dataset:
    """Decode stored pixels, respecting a file reader's existing coordinate choices."""
    bands = {
        name: _prepare_for_decode(band).variable
        for name, band in raster.data_vars.items()
    }
    raw = raster.assign(bands)

    if decode_coords:
        return xr.decode_cf(raw, decode_coords="all")

    return xr.decode_cf(
        raw,
        concat_characters=False,
        decode_times=False,
        decode_timedelta=False,
        decode_coords=False,
    )


def mask_missing(array: xr.DataArray) -> xr.DataArray:
    """Hide invalid pixels in Explorer without converting stored measurements."""
    packing = array.gs.packing
    if packing is None:
        return array

    shown = _mask_invalid(array, packing, None)

    return attrs.clear_attrs(shown, CFPacking)


def mask_with_np(
    raster: xr.DataArray, mask: np.ndarray, *, fill: float | int | None = None
) -> xr.DataArray:
    """Apply a positional mask whose shape follows the raster's spatial axes."""
    dims = raster.gs.spatial_dims
    if dims is None:
        raise ValueError("a NumPy mask requires known spatial dimensions")
    shape = tuple(raster.sizes[dim] for dim in dims)
    if mask.shape != shape:
        raise ValueError(
            f"mask is shaped {mask.shape} but the spatial shape is {shape}; "
            "pass a DataArray to mask along named axes"
        )
    return mask_with_da(raster, xr.DataArray(mask, dims=dims), fill=fill)


def mask_with_da(
    raster: xr.DataArray, mask: xr.DataArray, *, fill: float | int | None = None
) -> xr.DataArray:
    """Keep True pixels using native named alignment and the packing fill value."""
    if mask.dtype != bool:
        raise ValueError(f"mask is {mask.dtype}, not boolean; pass a comparison")
    if raster.gs.crs is not None and mask.gs.crs is not None:
        if raster.gs.crs != mask.gs.crs:
            raise ValueError("mask and raster have different CRSs")
        # Rotated rasters can share pixel indexes but have different transforms.
        if raster.gs.geobox != mask.gs.geobox:
            raise xr.AlignmentError("mask and raster must share a grid")

    # Equivalent CRS carriers can have different scalar placeholder values.
    # Keep the raster's carrier rather than merging it with the condition's.
    if mask.odc.crs_coord is not None:
        mask = mask.drop_vars(mask.odc.crs_coord.name)

    if fill is not None:
        previous = raster.gs.packing
        raster = raster.gs.write_nodata(fill)
        if previous is not None:
            raster = _mask_invalid(raster, previous, fill)

    code = raster.gs.nodata
    if code is None:
        if raster.dtype.kind != "f":
            raise ValueError(f"{str(raster.name)!r} carries no fill value in packing")
        code = np.nan

    # An explicit replacement makes xarray require matching indexes.
    masked = raster.where(mask, raster.dtype.type(code))
    masked.encoding = dict(raster.encoding)

    return masked


def prepare_for_warp(band: xr.DataArray, packing: CFPacking) -> xr.DataArray:
    """Give a single-code resampler one missing value for all invalid pixels."""
    code = packing.nodata
    # NaN is also missing when a floating band declares a numeric fill.
    replace_nan = band.dtype.kind == "f" and code is not None and not np.isnan(code)
    if (
        not replace_nan
        and packing.valid_bounds == (None, None)
        and packing.missing_value in (None, code)
    ):
        return band

    if code is None:
        raise ValueError(
            f"{band.name!r} has no single fill value for resampling. "
            "Decode with mask_and_scale() before reprojecting."
        )

    return _mask_invalid(band, packing, code)
