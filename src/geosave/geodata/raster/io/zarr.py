"""Open and write raster Datasets and trees as Zarr stores.

xarray writes and reads the store. The codecs add what a Zarr group cannot
state on its own: CF axes, each array's fill value, and member order.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, TypedDict, Unpack, cast, overload

import dask.array
import numpy as np
import xarray as xr
import zarr
from odc.geo.geobox import GeoBox
from odc.geo.xr import xr_coords
from upath import UPath
from xarray.core.types import T_Chunks

from geosave.geodata.raster.io.codecs.base import (
    Codec,
    decode_dataset,
    decode_tree,
    encode_dataset,
    encode_tree,
)
from geosave.geodata.raster.io.codecs.cf import PACKING, PIXELS, SPATIAL_AXES
from geosave.geodata.raster.io.encoding import check_encoding, split_encoding
from geosave.geodata.raster.transform.packing import storage_packing
from geosave.geodata.raster.utils.rasters import time_coordinates
from geosave.geodata.utils import storage
from geosave.typing import StorageOptions, URLPath

if TYPE_CHECKING:
    from dask.delayed import Delayed

    from geosave.typing import Dataset, DataTree

type ZarrChunkSpec = T_Chunks

SUFFIXES = (".zarr",)
_ZARR_FORMAT = 3
_VARIABLE_ORDER_ATTR = "zarr_variable_order"
_GROUP_ORDER_ATTR = "zarr_group_order"


class ZarrOpenOptions(TypedDict, total=False):
    """Optional xarray behavior supported when opening Zarr.

    CF decoding options are absent because disabling them drops `spatial_ref`,
    the time axis, or the spatial index.

    Omitted keys use xarray or Zarr defaults, except `consolidated=False`,
    which GeoSave supplies. The reader enables grid-mapping coordinate decoding.

    Attributes:
        synchronizer: Zarr synchronization object where the backend supports
            it. The current Zarr 3 library warns that this is unimplemented.
        drop_variables: One variable name or a sequence to exclude while opening.
        consolidated: Require consolidated metadata when True; False reads
            ordinary metadata. None delegates metadata discovery to xarray.
        overwrite_encoded_chunks: Discard stored chunk sizes from each variable's
            encoding when opening with a different requested chunk layout.
        chunk_store: Separate store for chunk data where the backend supports
            it. The current Zarr 3 library warns that this is unimplemented.
        decode_timedelta: Decode CF duration variables as timedeltas; False
            retains numbers, and None delegates the decoding policy.
        use_zarr_fill_value_as_mask: Use the Zarr fill value as missing-value
            metadata for CF decoding with `mask_and_scale=True`. False ignores
            it; None delegates to the store-format policy.
        chunked_array_type: Registered xarray chunk manager, such as `"dask"`.
        from_array_kwargs: Extra keywords for the chunk manager's `from_array`
            operation, such as options for `dask.array.from_array`.
    """

    synchronizer: Any
    drop_variables: str | Sequence[str]
    consolidated: bool | None
    overwrite_encoded_chunks: bool
    chunk_store: Any
    decode_timedelta: bool | None
    use_zarr_fill_value_as_mask: bool | None
    chunked_array_type: str | None
    from_array_kwargs: dict[str, Any] | None


class ZarrWriteOptions(TypedDict, total=False):
    """Optional xarray behavior supported when writing Zarr.

    Layout options are absent on purpose: a store holds one raster at its
    root, in the Zarr format this writer fixes. `region` is absent because this writer fixes `mode`, which it forbids;
    `write_zarr_region` writes a piece into an existing store.

    Omitted keys use xarray or Zarr defaults, except `consolidated=False`.
    GeoSave writes Zarr format 3 and supplies per-variable fill encodings.

    Attributes:
        encoding: Variable names mapped to storage settings such as `dtype`,
            `chunks`, packing, and fill values. Each array uses the band's
            stored nodata code unless you explicitly set `fill_value`.
        consolidated: Consolidate metadata when True; False leaves it ordinary.
            None delegates to xarray and the installed Zarr implementation.
        safe_chunks: Require each Dask chunk to cover complete storage chunks.
            False disables this check; it does not align the chunks itself.
        align_chunks: Rechunk Dask arrays to align with the requested Zarr chunk
            boundaries before writing.
        write_empty_chunks: Store chunks consisting entirely of the fill value
            when True; False omits them. None uses encoding or Zarr defaults.
        chunkmanager_store_kwargs: Extra keywords for the chunk manager's
            `store` operation, such as options for `dask.array.store`.
        synchronizer: Zarr synchronization object where the backend supports
            it. The current Zarr 3 library warns that this is unimplemented.
    """

    encoding: Mapping[Hashable, Mapping[str, Any]] | Mapping[str, Any]
    consolidated: bool | None
    safe_chunks: bool
    align_chunks: bool
    write_empty_chunks: bool | None
    chunkmanager_store_kwargs: dict[str, Any] | None
    synchronizer: Any


def record_variable_order(raster: xr.Dataset) -> xr.Dataset:
    """Write the Dataset's own variable order into its attrs.

    Args:
        raster: Raster about to be written.

    Returns:
        Raster with its variable order recorded in storage attrs, or `raster`
        itself where it holds no variables to order.
    """
    if not raster.data_vars:
        return raster
    names = [str(name) for name in raster.data_vars]
    return raster.assign_attrs({_VARIABLE_ORDER_ATTR: names})


def restore_variable_order(raster: xr.Dataset) -> xr.Dataset:
    """Put the variables back in the order the store was written in.

    A Zarr group lists its members in no order, so the written one is read from
    storage attrs. Variables it does not name trail the ones it does, which is
    where a variable written by something else ends up.

    Args:
        raster: Dataset as the store listed it.

    Returns:
        Dataset holding the same variables, ordered as written and without
        the order attr, or `raster` itself where the store names no order.
    """
    order = raster.attrs.get(_VARIABLE_ORDER_ATTR)
    if order is None:
        return raster
    named = [name for name in order if name in raster.data_vars]
    trailing = [name for name in raster.data_vars if name not in named]
    ordered = raster[[*named, *trailing]].assign_coords(raster.coords)
    # The order is restored, so the attr would only leak into other formats.
    ordered.attrs = dict(raster.attrs)
    del ordered.attrs[_VARIABLE_ORDER_ATTR]
    return ordered


def encode_fill_value(raster: xr.Dataset) -> xr.Dataset:
    """State each variable's absent value as its Zarr array's own fill value.

    A Zarr array carries a fill value of its own, defaulting to zero, and that
    is what a GDAL reader masks on. The CF `_FillValue` attr rides alongside
    for a CF reader but is not read as the array's own.

    Args:
        raster: Raster about to be written.

    Returns:
        Shallow copy whose variables declaring an absent value carry it as
        `encoding["fill_value"]`; the others leave Zarr its default.

    Examples:
        >>> encode_fill_value(raster).red.encoding["fill_value"]
        0
    """
    encoded = raster.copy(deep=False)

    for variable in encoded.data_vars.values():
        packing = storage_packing(variable)
        if packing is not None and packing.nodata is not None:
            variable.encoding["fill_value"] = packing.nodata

    return encoded


FILL_VALUE = Codec(encode_fill_value)
VARIABLE_ORDER = Codec(record_variable_order, restore_variable_order)

# Time cells stay start/end coordinates; Zarr stores datetimes as they are.
CODECS = (FILL_VALUE, PACKING, SPATIAL_AXES, VARIABLE_ORDER)


def _with_fill_values(
    variables: Mapping[Hashable, xr.Variable], encoding: Mapping[Any, Any]
) -> dict[Hashable, Any]:
    """Keep each array's fill when xarray replaces a named variable's encoding."""
    result = dict(encoding)
    for name, settings in encoding.items():
        stored = variables[name].encoding
        if "fill_value" in stored:
            result[name] = {"fill_value": stored["fill_value"], **settings}
    return result


def record_group_order(tree: xr.DataTree) -> xr.DataTree:
    """Write each node's child order into its attrs.

    A Zarr group lists its subgroups in no order either.

    Args:
        tree: Tree about to be written.

    Returns:
        Copy whose nodes with children name them, in order, in storage attrs.
    """
    recorded = tree.copy()
    for node in recorded.subtree:
        if node.children:
            node.attrs[_GROUP_ORDER_ATTR] = list(node.children)
    return recorded


def restore_group_order(tree: xr.DataTree) -> xr.DataTree:
    """Put every node's children back in the order the store was written in.

    Children the stored order does not name trail the ones it does.

    Args:
        tree: Tree as the store listed it.

    Returns:
        Tree of the same groups, ordered as written and without the order attrs.
    """
    nodes: dict[str, xr.Dataset] = {}
    _restore_node(tree, nodes)
    return xr.DataTree.from_dict(nodes)


def _restore_node(node: xr.DataTree, nodes: dict[str, xr.Dataset]) -> None:
    """Add `node`, then its descendants in written order, to `nodes`."""
    dataset = node.to_dataset(inherit=False)
    order = dataset.attrs.pop(_GROUP_ORDER_ATTR, [])
    nodes[node.path] = dataset
    names = [name for name in order if name in node.children]
    for name in node.children:
        if name not in names:
            names.append(name)
    for name in names:
        _restore_node(node.children[name], nodes)


@overload
def write_zarr(
    raster: xr.Dataset,
    destination: URLPath,
    *,
    compute: Literal[True] = True,
    overwrite: bool = False,
    storage_options: StorageOptions | None = None,
    **write_options: Unpack[ZarrWriteOptions],
) -> UPath: ...


@overload
def write_zarr(
    raster: xr.Dataset,
    destination: URLPath,
    *,
    compute: Literal[False],
    overwrite: bool = False,
    storage_options: StorageOptions | None = None,
    **write_options: Unpack[ZarrWriteOptions],
) -> Delayed: ...


def write_zarr(
    raster: xr.Dataset,
    destination: URLPath,
    *,
    compute: bool = True,
    overwrite: bool = False,
    storage_options: StorageOptions | None = None,
    **write_options: Unpack[ZarrWriteOptions],
) -> UPath | Delayed:
    """Write a raster as one Zarr store.

    A Zarr group records no member order, so the variable order travels in
    storage attrs for `open_zarr` to restore. Each variable's fill value is
    written as its array's own, which is what a GDAL reader masks on.

    Args:
        raster: Raster Dataset.
        destination: Output path, fsspec URL, or UPath carrying its
            `storage_options`, ending in `.zarr`.
        compute: False returns one native `dask.Delayed`; computing it writes
            the store and returns its path.
        overwrite: Replace an existing destination when true.
        storage_options: Options for the filesystem a URL names.
        **write_options: Supported xarray Zarr write options.

    Returns:
        Path of the store actually written, or one delayed result.

    Raises:
        FileExistsError: The destination exists and overwrite is false.
        KeyError: An encoding names no variable of the raster.
        ValueError: The destination does not end in `.zarr`.

    Examples:
        >>> write_zarr(raster, "scene.zarr")
        UPath('/abs/scene.zarr')
    """
    store = storage.create_upath(destination, storage_options)
    storage.check_destination(store, SUFFIXES, overwrite=overwrite)

    encoding = write_options.get("encoding")
    check_encoding(raster.variables, encoding)
    encoded = encode_dataset(raster, CODECS, encoding=encoding)
    if encoding:
        write_options["encoding"] = _with_fill_values(encoded.variables, encoding)

    write = partial(_store, encoded, store, overwrite=overwrite, **write_options)
    return storage.defer(write, compute=compute)


@overload
def write_zarr_tree(
    tree: xr.DataTree,
    destination: URLPath,
    *,
    compute: Literal[True] = True,
    overwrite: bool = False,
    storage_options: StorageOptions | None = None,
    **write_options: Unpack[ZarrWriteOptions],
) -> UPath: ...


@overload
def write_zarr_tree(
    tree: xr.DataTree,
    destination: URLPath,
    *,
    compute: Literal[False],
    overwrite: bool = False,
    storage_options: StorageOptions | None = None,
    **write_options: Unpack[ZarrWriteOptions],
) -> Delayed: ...


def write_zarr_tree(
    tree: xr.DataTree,
    destination: URLPath,
    *,
    compute: bool = True,
    overwrite: bool = False,
    storage_options: StorageOptions | None = None,
    **write_options: Unpack[ZarrWriteOptions],
) -> UPath | Delayed:
    """Write a raster tree as one Zarr store with a group per node.

    Each group is encoded as `write_zarr` encodes a raster, and the group
    order travels in storage attrs alongside each group's variable order.

    Args:
        tree: Tree of raster Datasets.
        destination: Output path, fsspec URL, or UPath carrying its
            `storage_options`, ending in `.zarr`.
        compute: False returns one native `dask.Delayed`; computing it writes
            the store and returns its path.
        overwrite: Replace an existing destination when true.
        storage_options: Options for the filesystem a URL names.
        **write_options: Supported xarray Zarr write options. `encoding` is
            keyed by variable name and reaches every group holding it.

    Returns:
        Path of the store actually written, or one delayed result.

    Raises:
        FileExistsError: The destination exists and overwrite is false.
        KeyError: An encoding names no variable of the tree.
        ValueError: The destination does not end in `.zarr`.

    Examples:
        >>> write_zarr_tree(tree, "scene.zarr")
        UPath('/abs/scene.zarr')
    """
    store = storage.create_upath(destination, storage_options)
    storage.check_destination(store, SUFFIXES, overwrite=overwrite)

    encoding = write_options.get("encoding")
    encoded = encode_tree(tree, CODECS, encoding=encoding)
    encoded = record_group_order(encoded)
    if encoding:
        grouped = split_encoding(encoded, encoding)
        for node in encoded.subtree:
            grouped[node.path] = _with_fill_values(node.variables, grouped[node.path])
        write_options["encoding"] = grouped

    write = partial(
        _store,
        encoded,
        store,
        overwrite=overwrite,
        # A group's grid mapping must sit in that group for its CF decoding.
        write_inherited_coords=True,
        **write_options,
    )
    return storage.defer(write, compute=compute)


def create_zarr(
    raster: xr.Dataset,
    geobox: GeoBox,
    destination: URLPath,
    *,
    chunks: int,
    overwrite: bool = False,
    storage_options: StorageOptions | None = None,
) -> UPath:
    """Create an empty Zarr store for a raster like `raster` on a larger grid.

    The store keeps the variables, dtypes, attrs and non-spatial coordinates
    of `raster` on `geobox`. Creating it reads those coordinates and leaves
    the pixels for `write_zarr_region` to fill piece by piece. A pixel never
    written reads as its variable's fill value.

    Args:
        raster: One piece of the raster, such as its first chunk; its
            variables end in the `y` and `x` dimensions.
        geobox: Grid of the whole raster.
        destination: Output path, fsspec URL, or UPath carrying its
            `storage_options`, ending in `.zarr`.
        chunks: Height and width in pixels of a stored chunk.
        overwrite: Replace an existing destination when true.
        storage_options: Options for the filesystem a URL names.

    Returns:
        Path of the store.

    Raises:
        FileExistsError: The destination exists and overwrite is false.
        ValueError: The destination does not end in `.zarr`.

    Examples:
        >>> store = create_zarr(first, scene.gs.geobox, "product.zarr", chunks=2048)
        >>> write_zarr_region(first, store)
    """
    store = storage.create_upath(destination, storage_options)
    storage.check_destination(store, SUFFIXES, overwrite=overwrite)

    height, width = geobox.shape
    whole = xr.Dataset(coords=xr_coords(geobox, always_yx=True), attrs=raster.attrs)
    # The axes are stated as the piece states them, over the whole grid.
    whole["y"].attrs = dict(raster["y"].attrs)
    whole["x"].attrs = dict(raster["x"].attrs)
    for name, coord in raster.coords.items():
        if name not in whole.coords and {"y", "x"}.isdisjoint(coord.dims):
            # The deferred pixel write below also skips lazy coordinates.
            whole.coords[name] = coord.variable.compute()

    for name, variable in raster.data_vars.items():
        shape = (*variable.shape[:-2], height, width)
        stored_chunks = (*variable.shape[:-2], chunks, chunks)
        # Lazy and never computed: only the array's shape and dtype are stored.
        pixels = dask.array.zeros(shape, dtype=variable.dtype, chunks=stored_chunks)
        whole[name] = (variable.dims, pixels, variable.attrs)

    encoded = encode_dataset(whole, CODECS)
    encoded.to_zarr(
        str(store),
        mode="w" if overwrite else "w-",
        zarr_format=_ZARR_FORMAT,
        storage_options=dict(store.storage_options) or None,
        consolidated=False,
        compute=False,
    )
    return store.absolute()


def write_zarr_region(
    raster: xr.Dataset,
    store: URLPath,
    *,
    storage_options: StorageOptions | None = None,
) -> None:
    """Write a piece of a raster into its place in an existing Zarr store.

    The piece is placed by its `y` and `x` coordinates, which must be a run
    of the store's. A time series must include every date in stored order.
    Pixels are written as supplied. The store keeps the attrs, packing and
    coordinates `create_zarr` gave it.

    Args:
        raster: Piece of the stored raster, with the store's variables in
            their stored dtype.
        store: Store made by `create_zarr`.
        storage_options: Options for the filesystem a URL names.

    Raises:
        KeyError: The piece's coordinates are not a run of the store's.
        ValueError: Time coordinates, band dimensions or dtypes differ from
            the store's.

    Examples:
        >>> write_zarr_region(chunk, "product.zarr")
    """
    path = storage.create_upath(store, storage_options)
    # Check the whole piece before Zarr can cast or broadcast any band.
    with open_zarr(path) as stored:
        rows = find_axis_slice(stored["y"].values, raster["y"].values, "y")
        columns = find_axis_slice(stored["x"].values, raster["x"].values, "x")

        # Zarr may reopen the same instants at nanosecond precision.
        dates = time_coordinates(raster)
        stored_dates = time_coordinates(stored)
        if set(dates.coords) != set(stored_dates.coords) or any(
            not np.array_equal(dates[name], stored_dates[name]) for name in dates.coords
        ):
            raise ValueError("the piece's time coordinates differ from the store's")

        region = stored.isel(y=rows, x=columns)
        for name, variable in raster.data_vars.items():
            target = region[name]
            if variable.dims != target.dims or variable.shape != target.shape:
                raise ValueError(f"{name!r} must match the stored region's dimensions")
            if variable.dtype != target.dtype:
                raise ValueError(
                    f"{name!r} has dtype {variable.dtype}, expected the stored "
                    f"dtype {target.dtype}. Write the piece in stored values."
                )

    group = zarr.open_group(
        str(path),
        mode="r+",
        zarr_format=_ZARR_FORMAT,
        storage_options=dict(path.storage_options) or None,
    )
    for name, variable in raster.data_vars.items():
        # xarray would pack the pixels again by the store's scale and offset.
        array = cast(zarr.Array, group[str(name)])
        array[..., rows, columns] = np.asarray(variable.data)


def find_axis_slice(
    stored_coords: np.ndarray, region_coords: np.ndarray, axis: str
) -> slice:
    """Find the contiguous slice of a stored axis matching the region's coordinates.

    Raises:
        KeyError: The piece does not lie on the store's coordinates.
    """
    starts = np.flatnonzero(stored_coords == region_coords[0])
    if starts.size == 0:
        raise KeyError(f"the piece's first {axis} is not a coordinate of the store")

    start = int(starts[0])
    stop = start + region_coords.size
    if not np.array_equal(stored_coords[start:stop], region_coords):
        raise KeyError(f"the piece's {axis} coordinates are not a run of the store's")

    return slice(start, stop)


def _store(
    encoded: xr.Dataset | xr.DataTree, store: UPath, *, overwrite: bool, **options: Any
) -> UPath:
    """Hand an encoded raster or tree to xarray's Zarr writer.

    `mode="w-"` refuses a destination that appeared since it was checked.
    """
    options.setdefault("consolidated", False)
    encoded.to_zarr(
        str(store),
        mode="w" if overwrite else "w-",
        zarr_format=_ZARR_FORMAT,
        # zarr refuses empty storage_options for a local path.
        storage_options=dict(store.storage_options) or None,
        compute=True,
        **options,
    )
    return store.absolute()


def open_zarr(
    source: URLPath,
    *,
    group: str | None = None,
    chunks: ZarrChunkSpec = None,
    mask_and_scale: bool = False,
    storage_options: StorageOptions | None = None,
    **open_options: Unpack[ZarrOpenOptions],
) -> Dataset:
    """Open one Zarr group as a Dataset.

    Args:
        source: Local Zarr path, fsspec URL, or UPath.
        group: Group path to open; None opens the root group.
        chunks: Chunk configuration for the opened arrays.
        mask_and_scale: Mask missing and out-of-range stored pixels before
            applying the CF scale and offset.
        storage_options: Options for the filesystem a URL names.
        **open_options: Supported xarray Zarr opening options.

    Returns:
        Dataset with stored variable order. Child groups are not opened;
        use `open_zarr_tree` for the hierarchy. Closing releases the store.

    Examples:
        >>> open_zarr("scene.zarr", group="s2/r10m").gs.variable_names
        ('B04', 'B08')
    """
    options: dict[str, Any] = dict(open_options)
    options.setdefault("consolidated", False)
    options.setdefault("decode_coords", "all")
    store = storage.create_upath(source, storage_options)
    stored = xr.open_dataset(
        str(store),
        engine="zarr",
        group=group,
        chunks=chunks,
        # Pixel validity limits apply to stored numbers, before scaling.
        mask_and_scale=False,
        # zarr refuses empty storage_options for a local path.
        storage_options=dict(store.storage_options) or None,
        **options,
    )
    try:
        decode = mask_and_scale and options.get("decode_cf") is not False
        opened = decode_dataset(stored, (PIXELS, *CODECS) if decode else CODECS)

        opened.attrs.pop(_GROUP_ORDER_ATTR, None)
        opened.encoding["source"] = str(store.absolute())
        if opened is not stored:
            opened.set_close(stored.close)
        return cast("Dataset", opened)
    except BaseException:
        stored.close()
        raise


def open_zarr_tree(
    source: URLPath,
    *,
    chunks: ZarrChunkSpec = None,
    mask_and_scale: bool = False,
    storage_options: StorageOptions | None = None,
    **open_options: Unpack[ZarrOpenOptions],
) -> DataTree:
    """Open a whole Zarr store as a DataTree, including root-only stores.

    Args:
        source: Local Zarr path, fsspec URL, or UPath.
        chunks: Chunk configuration for the opened arrays.
        mask_and_scale: Mask missing and out-of-range stored pixels before
            applying the CF scale and offset.
        storage_options: Options for the filesystem a URL names.
        **open_options: Supported `xarray.open_datatree` options.

    Returns:
        DataTree with stored group and variable order. Closing releases the store.

    Examples:
        >>> list(open_zarr_tree("scene.zarr").gs.datasets)
        ['s2/r10m', 's2/r20m']
    """
    options: dict[str, Any] = dict(open_options)
    options.setdefault("consolidated", False)
    options.setdefault("decode_coords", "all")
    store = storage.create_upath(source, storage_options)
    stored = xr.open_datatree(
        str(store),
        engine="zarr",
        chunks=chunks,
        mask_and_scale=False,
        storage_options=dict(store.storage_options) or None,
        **options,
    )
    try:
        decode = mask_and_scale and options.get("decode_cf") is not False
        decoded = decode_tree(stored, (PIXELS, *CODECS) if decode else CODECS)

        opened = restore_group_order(decoded)
        opened.set_close(stored.close)
        return cast("DataTree", opened)
    except BaseException:
        stored.close()
        raise
