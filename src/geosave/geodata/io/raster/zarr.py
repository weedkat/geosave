"""Open and write raster Datasets and trees as Zarr stores.

xarray stores each Dataset variable as a named Zarr array. GeoSave preserves
member order and uses each band's nodata code for its native array fill.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack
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

from geosave.geodata.conventions import TIME_COORDINATE
from geosave.geodata.io import storage
from geosave.geodata.io.raster import ZARR_SUFFIXES, cf
from geosave.typing import StorageOptions, URLPath

if TYPE_CHECKING:
    from dask.delayed import Delayed

    from geosave.typing import Dataset, DataTree

type ZarrChunkSpec = T_Chunks

_ZARR_FORMAT = 3
_VARIABLE_ORDER = "zarr_variable_order"
_GROUP_ORDER = "zarr_group_order"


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

    GeoSave writes a complete Dataset or DataTree as a Zarr v3 store.
    It defaults to `consolidated=False` and supplies per-variable fills.
    Use `write_zarr_region` to write a piece into an existing store.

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

    encoding: cf.VariableEncodings
    consolidated: bool | None
    safe_chunks: bool
    align_chunks: bool
    write_empty_chunks: bool | None
    chunkmanager_store_kwargs: dict[str, Any] | None
    synchronizer: Any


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
        KeyError: An encoding key does not match a stored variable.
        ValueError: The destination does not end in `.zarr`.

    Examples:
        >>> write_zarr(raster, "scene.zarr")
        UPath('/abs/scene.zarr')
    """
    store = storage.resolve_destination(
        destination, ZARR_SUFFIXES, overwrite=overwrite, storage_options=storage_options
    )

    encoding = write_options.get("encoding") or {}
    raster = _write_zarr_metadata(raster, encoding)
    write_options["encoding"] = cf.write_encodings(raster, encoding)

    write = partial(
        _write_zarr_store, raster, store, overwrite=overwrite, **write_options
    )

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
        KeyError: An encoding key does not match a variable in any group.
        ValueError: The destination does not end in `.zarr`.

    Examples:
        >>> write_zarr_tree(tree, "scene.zarr")
        UPath('/abs/scene.zarr')
    """
    store = storage.resolve_destination(
        destination, ZARR_SUFFIXES, overwrite=overwrite, storage_options=storage_options
    )

    encoding = write_options.get("encoding") or {}
    tree = cf.standalone_tree(tree).map_over_datasets(_write_zarr_metadata, encoding)
    for node in tree.subtree:
        if node.children:
            node.attrs[_GROUP_ORDER] = list(node.children)
    write_options["encoding"] = cf.write_encodings(tree, encoding)

    write = partial(
        _write_zarr_store,
        tree,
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

    The store keeps the variables, dtypes, attrs and nonspatial data
    of `raster` on `geobox`. Creating it reads the nonspatial data and leaves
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
    store = storage.resolve_destination(
        destination, ZARR_SUFFIXES, overwrite=overwrite, storage_options=storage_options
    )

    height, width = geobox.shape
    whole = xr.Dataset(coords=xr_coords(geobox, always_yx=True), attrs=raster.attrs)

    # The axes are stated as the piece states them, over the whole grid.
    whole["y"].attrs = dict(raster["y"].attrs)
    whole["x"].attrs = dict(raster["x"].attrs)
    for name, coord in raster.coords.items():
        if name not in whole.coords and {"y", "x"}.isdisjoint(coord.dims):
            # The deferred pixel write below also skips lazy coordinates.
            whole.coords[name] = coord.variable.compute()

    bands = {}
    for name, variable in raster.data_vars.items():
        if name not in raster.gs.spatial_vars:
            bands[name] = variable.variable.compute()
            continue
        shape = (*variable.shape[:-2], height, width)
        stored_chunks = (*variable.shape[:-2], chunks, chunks)
        # Lazy and never computed: only the array's shape and dtype are stored.
        empty_array = dask.array.zeros(
            shape, dtype=variable.dtype, chunks=stored_chunks
        )
        bands[name] = xr.Variable(variable.dims, empty_array, variable.attrs)

    whole = _write_zarr_metadata(whole.assign(bands), encoding={})
    # Let xarray write the metadata and eager coordinates, leaving pixels unwritten.
    return _write_zarr_store(whole, store, overwrite=overwrite, compute=False)


def write_zarr_region(
    raster: xr.Dataset,
    store: URLPath,
    *,
    storage_options: StorageOptions | None = None,
) -> None:
    """Write a piece of a raster into its place in an existing Zarr store.

    The piece is placed by its `y` and `x` coordinates, which must be a run
    of the store's. A time series must include every date in stored order.
    Values are written as supplied. The store keeps the attrs, packing and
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
    with open_zarr(path) as destination:
        rows = _axis_slice(destination, raster, "y")
        columns = _axis_slice(destination, raster, "x")

        # Zarr may reopen the same instants at nanosecond precision.
        for name in (TIME_COORDINATE, *raster.gs.nonspatial_vars):
            if (name in raster) != (name in destination) or (
                name in raster and not np.array_equal(raster[name], destination[name])
            ):
                raise ValueError(f"the piece's {name!r} differs from the store's")

        region = destination.isel(y=rows, x=columns)
        for name in raster.gs.spatial_vars:
            variable, target = raster[name], region[name]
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
    for name in raster.gs.spatial_vars:
        # xarray would pack the values again by the store's scale and offset.
        array = cast(zarr.Array, group[str(name)])
        array[..., rows, columns] = np.asarray(raster[name].data)


def _axis_slice(store: xr.Dataset, piece: xr.Dataset, axis: str) -> slice:
    """Locate a contiguous run of stored coordinates, including descending axes."""
    stored = store.indexes[axis]
    labels = piece[axis].values
    window = stored.slice_indexer(labels[0], labels[-1])
    if not np.array_equal(stored[window], labels):
        raise KeyError(f"the piece's {axis} coordinates are not a run of the store's")
    return window


def _write_zarr_store(
    raster: xr.Dataset | xr.DataTree, store: UPath, *, overwrite: bool, **options: Any
) -> UPath:
    """Hand an encoded raster or tree to xarray's Zarr writer.

    `mode="w-"` refuses a destination that appeared since it was checked.
    """
    options.setdefault("consolidated", False)
    raster.to_zarr(
        str(store),
        mode="w" if overwrite else "w-",
        zarr_format=_ZARR_FORMAT,
        # zarr refuses empty storage_options for a local path.
        storage_options=dict(store.storage_options) or None,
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
        mask_and_scale: Let xarray mask missing values and apply the CF
            scale and offset.
        storage_options: Options for the filesystem a URL names.
        **open_options: Supported xarray Zarr opening options.

    Returns:
        Dataset with stored variable order. Child groups are not opened;
        use `open_zarr_tree` for the hierarchy. Closing releases the store.

    Examples:
        >>> open_zarr("scene.zarr", group="s2/r10m").gs.spatial_vars
        ('B04', 'B08')
    """
    options = {"consolidated": False, "decode_coords": "all", **open_options}

    store = storage.create_upath(source, storage_options)
    dataset = xr.open_dataset(
        str(store),
        engine="zarr",
        group=group,
        chunks=chunks,
        mask_and_scale=mask_and_scale,
        # zarr refuses empty storage_options for a local path.
        storage_options=dict(store.storage_options) or None,
        **options,
    )

    with ExitStack() as handles:
        handles.callback(dataset.close)
        raster = _restore_dataset(dataset)
        raster.attrs.pop(_GROUP_ORDER, None)
        raster.encoding["source"] = str(store.absolute())
        raster.set_close(handles.pop_all().close)
        return cast("Dataset", raster)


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
        mask_and_scale: Let xarray mask missing values and apply the CF
            scale and offset.
        storage_options: Options for the filesystem a URL names.
        **open_options: Supported `xarray.open_datatree` options.

    Returns:
        DataTree with stored group and variable order. Closing releases the store.

    Examples:
        >>> with open_zarr_tree("scene.zarr") as tree:
        ...     print(list(tree["s2"].children))
        ['r10m', 'r20m']
    """
    options = {"consolidated": False, "decode_coords": "all", **open_options}

    store = storage.create_upath(source, storage_options)
    tree = xr.open_datatree(
        str(store),
        engine="zarr",
        chunks=chunks,
        mask_and_scale=mask_and_scale,
        storage_options=dict(store.storage_options) or None,
        **options,
    )

    with ExitStack() as handles:
        handles.callback(tree.close)
        opened = tree.map_over_datasets(_restore_dataset)
        for node in opened.subtree:
            order = node.attrs.pop(_GROUP_ORDER, None)
            if order and order != list(node.children):
                children = node.children
                # Keep groups added after GeoSave recorded the original order.
                node.children = {
                    name: children[name] for name in order if name in children
                } | dict(children)
        opened.set_close(handles.pop_all().close)
        return cast("DataTree", opened)


def _write_zarr_metadata(
    raster: xr.Dataset, encoding: cf.VariableEncodings
) -> xr.Dataset:
    """Preserve band order and use each band's nodata for unwritten chunks."""
    raster = cf.write_metadata(raster, encoding)
    if raster.data_vars:
        raster.attrs[_VARIABLE_ORDER] = list(raster.data_vars)

    for name, band in raster.data_vars.items():
        # Zarr's array fill is separate from the CF masking attribute.
        if "fill_value" in encoding.get(str(name), {}):
            continue

        fill = band.gs.nodata
        if fill is None:
            fill = band.encoding.get("_FillValue")
        if fill is not None:
            band.encoding["fill_value"] = fill

    return raster


def _restore_dataset(raster: xr.Dataset) -> xr.Dataset:
    """Restore the recorded band order, retaining variables added later."""
    raster = cf.restore_bounds(cf.drop_axis_attrs(raster))
    order = raster.attrs.pop(_VARIABLE_ORDER, None)
    if order is not None:
        names = [name for name in order if name in raster.data_vars]
        trailing = [name for name in raster.data_vars if name not in names]
        raster = raster[[*names, *trailing, *raster.coords]]

    return raster
