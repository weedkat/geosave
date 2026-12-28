"""Resolve local and remote files and manage temporary copies for I/O.

Use `local_read_path` when a library needs to reopen a file by name.
Use `stage_replacement` to publish a single file only after writing succeeds.
Zarr stores and Parquet tables can use the UPath filesystem directly.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from upath import UPath

if TYPE_CHECKING:
    from dask.delayed import Delayed

    from geosave.typing import StorageOptions, URLPath


def create_upath(path: URLPath, storage_options: StorageOptions | None = None) -> UPath:
    """Create the UPath of a path or URL, carrying its filesystem's options.

    Args:
        path: Local path, fsspec URL, or UPath.
        storage_options: Options for the filesystem a URL names, merged into
            any a UPath already carries.

    Returns:
        UPath whose `fs` and `path` address the path or URL. A local one, a
        `file://` URL included, is a `PosixUPath`, which is a `pathlib.Path`.

    Raises:
        ValueError: `storage_options` sets a key UPath reserves.

    Examples:
        >>> create_upath("s3://bucket/scene.tif", {"anon": True}).fs
        <s3fs.core.S3FileSystem ...>
        >>> create_upath("file:///data/scene.tif")
        PosixUPath('/data/scene.tif')
    """
    # upath's option types are open TypedDicts, so a checker cannot rule out a
    # key UPath reserves; one would silently choose another filesystem.
    options: dict[str, Any] = dict(storage_options or {})
    if reserved := sorted({"protocol", "chain_parser"} & set(options)):
        raise ValueError(
            f"storage_options cannot set {reserved}; the path's URL names its "
            f"filesystem"
        )
    created = UPath(path, **options)
    # A `file://` URL reads as a FilePath, which pathlib and GDAL do not take.
    if created.protocol in ("file", "local"):
        return UPath(created.path)
    return created


def resolve_destination(
    destination: URLPath,
    suffixes: Sequence[str],
    *,
    overwrite: bool,
    storage_options: StorageOptions | None = None,
) -> UPath:
    """Resolve a writer's output path and check it before preparing any data.

    Args:
        destination: Path or URL of the file or store.
        suffixes: Lowercase suffixes accepted by the writer.
        overwrite: Allow an existing destination.
        storage_options: Filesystem options for the destination.

    Returns:
        The destination with its filesystem options.

    Raises:
        ValueError: The suffix is not one of `suffixes`.
        FileExistsError: The destination exists and `overwrite` is false.
    """
    path = create_upath(destination, storage_options)
    if path.suffix.lower() not in suffixes:
        raise ValueError(
            f"destination {path.name!r} must end in one of {list(suffixes)}"
        )
    refuse_existing(path, overwrite=overwrite)
    return path


def refuse_existing(path: UPath, *, overwrite: bool) -> None:
    """Refuse a destination that exists, unless it may be replaced.

    A deferred write calls this again when computed, since the destination
    may have appeared after it was first checked.

    Args:
        path: Destination of one file or store.
        overwrite: Allow an existing destination.

    Raises:
        FileExistsError: The destination exists and `overwrite` is false.
    """
    if not overwrite and path.exists():
        raise FileExistsError(f"{path} exists; pass overwrite=True to replace it")


@contextmanager
def local_read_path(path: UPath) -> Generator[Path]:
    """Yield a filename a reader can reopen without downloading the file again.

    Args:
        path: Local or remote file to read.

    Yields:
        The original local path or a temporary copy of a remote file. Finish
        reading before leaving the context, when the copy is removed.
    """
    if isinstance(path, Path):
        yield path
        return

    with TemporaryDirectory() as folder:
        local = Path(folder) / path.name
        path.fs.get_file(path.path, str(local))
        yield local


@contextmanager
def stage_replacement(path: UPath, *, overwrite: bool) -> Generator[Path]:
    """Prepare a file in private and publish it only on successful exit.

    Local publication installs a complete file on the same filesystem.
    Remote publication uploads the file after rechecking the destination.
    The remote filesystem determines what readers see during the upload.

    Args:
        path: Final destination.
        overwrite: Allow replacement of an existing file.

    Yields:
        Temporary local path to write.
    """
    create_parent(path)
    # A local file must be staged on its destination filesystem for atomic install.
    local = isinstance(path, Path)
    if local:
        # A new destination can appear before a deferred write starts.
        refuse_existing(path, overwrite=overwrite)
    with TemporaryDirectory(
        dir=path.parent if local else None, prefix=".geosave-"
    ) as folder:
        prepared = Path(folder) / path.name
        yield prepared

        if not local:
            refuse_existing(path, overwrite=overwrite)
            path.fs.put_file(str(prepared), path.path)
        elif overwrite:
            prepared.replace(path)
        else:
            # Fail atomically if a second writer created the file in the meantime.
            path.hardlink_to(prepared)


def defer[Written](write: Callable[[], Written], *, compute: bool) -> Written | Delayed:
    """Run a checked write now, or hand it back as one Dask task.

    The write is passed whole, so a raster's lazy arrays stay out of the
    graph's dependencies and are computed by the write itself.

    Args:
        write: The write, taking no arguments and returning what it wrote.
        compute: False returns one `dask.Delayed` running `write` when computed.

    Returns:
        What `write` returns, or the delayed call of it.

    Examples:
        >>> defer(partial(store, raster, path), compute=False).compute()
        UPath('/abs/scene.zarr')
    """
    if compute:
        return write()
    from dask.delayed import delayed

    return delayed(write)()


def create_parent(path: UPath) -> None:
    """Create the folder a file is written in, where its filesystem has folders.

    Object stores such as S3 or Hugging Face buckets have none; a key is
    written whole, and some UPaths refuse `mkdir`.

    Args:
        path: The file about to be written.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    # pathlib's UnsupportedOperation, which object-store UPaths raise, is one.
    except NotImplementedError:
        pass
