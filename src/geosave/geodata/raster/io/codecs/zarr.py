"""Translate between GeoSave rasters and xarray groups for Zarr v3."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import xarray as xr

from geosave.geodata.raster.io.codecs import cf
from geosave.geodata.raster.transform.packing import decode_pixels, storage_packing

_VARIABLE_ORDER_ATTR = "zarr_variable_order"
_GROUP_ORDER_ATTR = "zarr_group_order"


def encode_group(
    raster: xr.Dataset,
    encoding: cf.VariableEncodings,
    *,
    children: Sequence[str] = (),
) -> xr.Dataset:
    """Prepare a raster's bands, grid and member order for one Zarr group.

    The Zarr array fill controls unwritten chunks and GDAL nodata. The CF
    `_FillValue` alone does not set it. Use the stored nodata code unless
    the caller supplied a Zarr `fill_value` for this variable.
    """
    group = cf.with_variable_encodings(raster, encoding)
    explicit_fills = {
        name for name, settings in encoding.items() if "fill_value" in settings
    }

    for name, band in group.data_vars.items():
        if name in explicit_fills:
            continue

        packing = storage_packing(band)
        if packing is not None and packing.nodata is not None:
            band.encoding["fill_value"] = packing.nodata

    group = cf.encode_packing(group)
    group = cf.encode_spatial_axes(group)

    # A Zarr group does not guarantee the order of its arrays or subgroups.
    if group.data_vars:
        group.attrs[_VARIABLE_ORDER_ATTR] = list(group.data_vars)
    if children:
        group.attrs[_GROUP_ORDER_ATTR] = list(children)

    return group


def decode_group(group: xr.Dataset, *, mask_and_scale: bool) -> xr.Dataset:
    """Restore band order and grid metadata, optionally decoding stored pixels."""
    order = group.attrs.get(_VARIABLE_ORDER_ATTR)
    if order is not None:
        names = [name for name in order if name in group.data_vars]
        trailing = [name for name in group.data_vars if name not in names]
        group = group[[*names, *trailing, *group.coords]]
        del group.attrs[_VARIABLE_ORDER_ATTR]

    raster = cf.decode_spatial_axes(group)
    raster.attrs.pop(_GROUP_ORDER_ATTR, None)
    if mask_and_scale:
        raster = decode_pixels(raster)

    return raster


def iter_decoded_groups(
    node: xr.DataTree, *, mask_and_scale: bool
) -> Iterator[tuple[str, xr.Dataset]]:
    """Yield each group path and its own decoded Dataset in the written order.

    Groups added by another writer follow the children recorded by GeoSave.
    """
    order = node.attrs.get(_GROUP_ORDER_ATTR, ())
    group = node.to_dataset(inherit=False)
    yield node.path, decode_group(group, mask_and_scale=mask_and_scale)

    names = [name for name in order if name in node.children]
    for name in node.children:
        if name not in names:
            names.append(name)

    for name in names:
        yield from iter_decoded_groups(
            node.children[name], mask_and_scale=mask_and_scale
        )
