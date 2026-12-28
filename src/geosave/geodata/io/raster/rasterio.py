"""Open GDAL rasters and write GeoTIFFs and COGs as one variable per band.

rioxarray reads and writes the values as a (band, y, x) array. Rasterio
reads file metadata, sets native GDAL properties and converts GeoTIFFs to COGs.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypedDict, Unpack, cast, overload

import rasterio
from odc.geo.geobox import GeoBox
from odc.geo.xr import xr_coords
import rioxarray
import xarray as xr
from fsspec.core import split_protocol
from rasterio.enums import MaskFlags
from rasterio.shutil import copy  # type: ignore[import-untyped]
from upath import UPath

from geosave import __path__ as package_paths
from geosave.errors import UnreadMaskWarning
from geosave.geodata.conventions import BAND_DIMENSION, PACKING_KEYS
from geosave.geodata.io import storage
from geosave.geodata.io.raster import GEOTIFF_SUFFIXES
from geosave.geodata.io.raster import geotiff
from geosave.geodata.io.raster.geotiff import (
    GeoTIFFMetadata,
    check_band_attr_names,
)
from geosave.typing import StorageOptions, URLPath

if TYPE_CHECKING:
    from dask.delayed import Delayed
    from rasterio.io import DatasetReader

    from geosave.typing import Dataset


# Filesystems GDAL reads itself, without an fsspec opener.
GDAL_PROTOCOLS = ("", "s3", "gs", "gcs", "az", "abfs", "http", "https", "hf")


class GeoTIFFOpenOptions(TypedDict, total=False):
    """Optional rioxarray behavior when reading one raster.

    GeoSave applies band selection after reading the header. Other options
    pass through to `rioxarray.open_rasterio` and Rasterio.

    Attributes:
        drop_variables: Variable names to omit after restoring band names.
        parse_coordinates: Ask rioxarray to generate spatial coordinates.
            By default GeoSave uses ODC alone for axis-aligned grids with a CRS.
        cache: Cache raster values as NumPy arrays. None lets rioxarray
            choose based on chunking; this is separate from GDAL's block cache.
        lock: Lock used for threaded lazy reads. False opens a separate file
            handle per request; a lock object serializes access to a handle.
        decode_times: Decode CF-encoded numeric dates instead of leaving them
            as numbers. GeoTIFF acquisition tags are handled separately.
        decode_timedelta: Decode CF duration variables as timedeltas; False
            retains numbers, and None delegates the decoding policy.
        overview_level: Zero-based rasterio overview index to open instead of
            full-resolution data, when the file has that reduced-resolution
            image. Omit to read the base image; -1 also selects the base image.
    """

    drop_variables: str | Iterable[str] | None
    parse_coordinates: bool | None
    cache: bool | None
    lock: Any
    decode_times: bool
    decode_timedelta: bool | None
    overview_level: int


class SharedTIFFWriteOptions(TypedDict, total=False):
    """Creation options shared by the GTiff and COG writers.

    Omitted keys use the selected driver's defaults. Driver and GDAL build
    determine which codecs and settings are available.

    Attributes:
        compress: Compression codec name, such as `"DEFLATE"` or `"LZW"`.
        predictor: Compression predictor: 1 disables prediction, 2 differences
            adjacent samples, and 3 predicts floating-point samples.
        num_threads: GDAL worker-thread count or `"ALL_CPUS"`.
        bigtiff: `"YES"` forces BigTIFF, `"NO"` forces classic TIFF;
            `"IF_NEEDED"` and `"IF_SAFER"` delegate size heuristics to GDAL.
        interleave: `"PIXEL"` stores bands together per pixel;
            `"BAND"` stores band planes separately.
        sparse_ok: Omit all-zero or all-nodata blocks from the TIFF allocation.
    """

    compress: str
    predictor: int
    num_threads: int | Literal["ALL_CPUS"]
    bigtiff: Literal["YES", "NO", "IF_NEEDED", "IF_SAFER"]
    interleave: Literal["PIXEL", "BAND"]
    sparse_ok: bool


class COGWriteOptions(SharedTIFFWriteOptions, total=False):
    """Creation options passed to GDAL's COG driver.

    See `SharedTIFFWriteOptions` for compression, layout and threading.

    Attributes:
        level: Compression level for DEFLATE, ZSTD, LERC_DEFLATE, LERC_ZSTD
            or LZMA. Lower levels favor faster compression.
        blocksize: Square tile side in pixels; GDAL requires a multiple of 16.
        overview_resampling: GDAL kernel used to build reduced-resolution
            overviews, such as `"NEAREST"`, `"AVERAGE"`, or `"BILINEAR"`.
        overview_count: Number of overview levels to include; 0 omits them.
    """

    level: int
    blocksize: int
    overview_resampling: str
    overview_count: int


class GTiffWriteOptions(SharedTIFFWriteOptions, total=False):
    """Creation options passed to GDAL's GTiff driver.

    See `SharedTIFFWriteOptions` for compression, layout and threading.

    Attributes:
        zlevel: DEFLATE compression effort, validated against GDAL's supported
            level range for its compression library.
        tiled: Write tiled blocks when True; False uses strips.
        blockxsize: Tile width in pixels when tiled; must be a multiple of 16.
        blockysize: Block height in pixels; tiled blocks need a multiple of 16.
        copy_src_overviews: Ask GDAL to copy existing source overviews. GeoSave
            creates this file from xarray data and supplies no source overviews.
        photometric: GDAL color interpretation, such as `"RGB"` or `"MINISBLACK"`.
        nbits: Stored bits per sample, subject to the pixel dtype and GDAL's
            supported bit depths; values must fit that storage representation.
    """

    zlevel: int
    tiled: bool
    blockxsize: int
    blockysize: int
    copy_src_overviews: bool
    photometric: str
    nbits: int


@overload
def write_geotiff(
    ds: xr.Dataset,
    path: URLPath,
    *,
    compute: Literal[True] = True,
    overwrite: bool = False,
    storage_options: StorageOptions | None = None,
    tiff_tags: bool = False,
    **options: Unpack[GTiffWriteOptions],
) -> UPath: ...


@overload
def write_geotiff(
    ds: xr.Dataset,
    path: URLPath,
    *,
    compute: Literal[False],
    overwrite: bool = False,
    storage_options: StorageOptions | None = None,
    tiff_tags: bool = False,
    **options: Unpack[GTiffWriteOptions],
) -> Delayed: ...


def write_geotiff(
    ds: xr.Dataset,
    path: URLPath,
    *,
    compute: bool = True,
    overwrite: bool = False,
    storage_options: StorageOptions | None = None,
    tiff_tags: bool = False,
    **options: Unpack[GTiffWriteOptions],
) -> UPath | Delayed:
    """Write one observation as named TIFF bands using native GDAL options.

    Args:
        ds: Each spatial variable becomes a band. Nonspatial variables are
            omitted. A `time` axis may hold one observation. Bands can have
            different units but must share dtype, encoding and flags.
            Variable names become GDAL band descriptions. Set a storage
            `_FillValue` before writing missing pixels as integers.
        path: Output path or URL ending in `.tif` or `.tiff`.
        compute: False returns one native `dask.Delayed`; computing it writes
            the file and returns its path.
        overwrite: Replace an existing file when true.
        storage_options: Options for the filesystem a URL names.
        tiff_tags: Write ACDD attrs as baseline TIFF tags, which any TIFF
            reader shows, instead of GDAL-only metadata: `title` as
            `TIFFTAG_DOCUMENTNAME`, `summary` as `TIFFTAG_IMAGEDESCRIPTION`,
            `license` as `TIFFTAG_COPYRIGHT`, `institution` as
            `TIFFTAG_ARTIST`, and `geosave <version>` as `TIFFTAG_SOFTWARE`.
            Reading maps the four tags back to their ACDD attrs either way.
        **options: GTiff creation options, passed to GDAL unchanged.

    Returns:
        The written file, or one delayed result.

    Raises:
        FileExistsError: The path exists and `overwrite` is false.
        ValueError: The suffix, observation count or storage dtype is unsupported.
        RasterValidationError: Invalid grid or incompatible bands.

    Examples:
        >>> write_geotiff(ds, "scene.tif", compress="DEFLATE")
        PosixUPath('scene.tif')
    """
    path = storage.resolve_destination(
        path, GEOTIFF_SUFFIXES, overwrite=overwrite, storage_options=storage_options
    )

    raster = geotiff.prepare_geotiff(ds, tiff_tags=tiff_tags)
    write = partial(
        _write_tiff, raster, path, cog=False, overwrite=overwrite, **options
    )
    return storage.defer(write, compute=compute)


@overload
def write_cog(
    ds: xr.Dataset,
    path: URLPath,
    *,
    compute: Literal[True] = True,
    overwrite: bool = False,
    storage_options: StorageOptions | None = None,
    tiff_tags: bool = False,
    **options: Unpack[COGWriteOptions],
) -> UPath: ...


@overload
def write_cog(
    ds: xr.Dataset,
    path: URLPath,
    *,
    compute: Literal[False],
    overwrite: bool = False,
    storage_options: StorageOptions | None = None,
    tiff_tags: bool = False,
    **options: Unpack[COGWriteOptions],
) -> Delayed: ...


def write_cog(
    ds: xr.Dataset,
    path: URLPath,
    *,
    compute: bool = True,
    overwrite: bool = False,
    storage_options: StorageOptions | None = None,
    tiff_tags: bool = False,
    **options: Unpack[COGWriteOptions],
) -> UPath | Delayed:
    """Write one observation as a Cloud Optimized GeoTIFF.

    A tiled GeoTIFF is written first, then GDAL's COG driver converts it,
    building overviews and ordering the file for range reads.

    Args:
        ds: Each spatial variable becomes a band. Nonspatial variables are
            omitted. A `time` axis may hold one observation. Bands can have
            different units but must share dtype, encoding and flags.
            Variable names become GDAL band descriptions. Set a storage
            `_FillValue` before writing missing pixels as integers.
        path: Output path or URL ending in `.tif` or `.tiff`.
        compute: False returns one native `dask.Delayed`; computing it writes
            the file and returns its path.
        overwrite: Replace an existing file when true.
        storage_options: Options for the filesystem a URL names.
        tiff_tags: Write ACDD attrs as baseline TIFF tags; see `write_geotiff`.
        **options: COG creation options, passed to GDAL unchanged.

    Returns:
        The written file, or one delayed result.

    Raises:
        FileExistsError: The path exists and `overwrite` is false.
        ValueError: The suffix, observation count or storage dtype is unsupported.
        RasterValidationError: Invalid grid or incompatible bands.

    Examples:
        >>> write_cog(ds, "s3://bucket/scene.tif", overview_resampling="AVERAGE")
        S3Path('s3://bucket/scene.tif')
    """
    path = storage.resolve_destination(
        path, GEOTIFF_SUFFIXES, overwrite=overwrite, storage_options=storage_options
    )

    raster = geotiff.prepare_geotiff(ds, tiff_tags=tiff_tags)
    write = partial(_write_tiff, raster, path, cog=True, overwrite=overwrite, **options)
    return storage.defer(write, compute=compute)


def _write_tiff(
    raster: xr.Dataset, path: UPath, *, cog: bool, overwrite: bool, **options: Any
) -> UPath:
    """Finish all band updates before converting to COG and publishing."""
    with storage.stage_replacement(path, overwrite=overwrite) as local:
        if cog:
            source = local.with_suffix(".source.tif")
            _write_gtiff(raster, source, tiled=True)
            copy(source, local, driver="COG", **options)
        else:
            _write_gtiff(raster, local, **options)
    return path


def _write_gtiff(raster: xr.Dataset, local: Path, **options: Any) -> None:
    """Stack at compute time so the DataArray writer packs decoded pixels."""
    first = next(iter(raster.data_vars.values()))
    ydim, xdim = raster.gs.spatial_dims
    array = raster.to_array(dim=BAND_DIMENSION).transpose(BAND_DIMENSION, ydim, xdim)
    # The Dataset's attrs are the file's tags. Packing joins them, and the
    # bands' colour interpretation records `rgb` below.
    array.attrs |= {key: first.attrs[key] for key in PACKING_KEYS if key in first.attrs}
    array.attrs.pop("rgb", None)
    array.encoding = {
        key: first.encoding[key]
        for key in ("dtype", *PACKING_KEYS)
        if key in first.encoding
    }

    # Use the selected affine without inferring a second one from coordinates.
    transform = cast("GeoBox", raster.gs.geobox).transform
    array = array.drop_vars([ydim, xdim], errors="ignore")
    array.rio.write_transform(transform, inplace=True)
    array.rio.set_spatial_dims(x_dim=xdim, y_dim=ydim, inplace=True)

    if array.chunks is not None:
        # Separate band writes recompress the same pixel-interleaved tile.
        # Group bands up to Dask's chunk target and keep spatial windows intact.
        array.data = array.data.rechunk({array.get_axis_num(BAND_DIMENSION): "auto"})

    array.rio.to_raster(
        str(local), driver="GTiff", recalc_transform=False, lock=True, **options
    )

    with rasterio.open(local, "r+") as dst:
        # A quarter turn can put both pixel sizes off the diagonal.
        # Restore the selected affine if rioxarray reduced it to axis scales.
        if dst.transform != transform:
            dst.transform = transform

        rgb = raster.gs.rgb
        roles = dict(zip(rgb, geotiff.RGB, strict=True)) if rgb else {}
        colors = first.gs.color_map or {}
        palette = {
            key: (*bytes.fromhex(color[1:]), 255) for key, color in colors.items()
        }
        interpretations = list(dst.colorinterp)
        for index, band in enumerate(raster.data_vars.values(), start=1):
            if (unit := band.gs.units) is not None:
                dst.set_band_unit(index, unit)
            if palette:
                dst.write_colormap(index, palette)
            elif band.name in roles:
                interpretations[index - 1] = roles[band.name]
        if roles and not palette:
            dst.colorinterp = interpretations


def open_geotiff(
    source: URLPath,
    *,
    chunks: Any = {},
    mask_and_scale: bool = False,
    storage_options: StorageOptions | None = None,
    **open_options: Unpack[GeoTIFFOpenOptions],
) -> Dataset:
    """Read a GeoTIFF, or any single raster GDAL reads, as one variable per band.

    Native band descriptions supply variable names. Undescribed bands
    use rioxarray's positional names such as `band_1`.

    Args:
        source: Local path or URI to a raster GDAL can open. An
            `hf://buckets/` URL is read through the bucket's S3 gateway.
        chunks: The default `{}` opens lazy Dask arrays with the file's tile
            shape when several tiles span a row. Full-width strips stay
            together. None uses rioxarray's lazy indexing without Dask.
        mask_and_scale: Decode CF packing to physical values instead of
            returning stored digital numbers.
        storage_options: Options for the filesystem a URL names. GDAL cannot
            see them, so Rasterio uses the UPath filesystem as its opener;
            without them, GDAL reads remote URLs lazily itself with its
            configured environment.
        **open_options: Supported rioxarray and rasterio open options.

    Returns:
        Dataset holding one variable per band, each `(y, x)`; a dated file
        carries its instant as a scalar `time` coordinate, not as attrs.
        ``TIFFTAG_DATETIME`` supplies whole seconds, then the filename stem
        supplies a fallback. ACDD coverage start and end restore the
        CF time bounds. A stem naming a
        whole period places the raster at its first instant.

    Raises:
        RasterioIOError: The file cannot be opened or read.
        ValueError: The file holds subdatasets or names one variable on two bands.

    Examples:
        >>> open_geotiff("scene.tif").gs.spatial_vars
        ('B04', 'B08')
        >>> open_geotiff("20190507_red.tif").time.item()
        datetime.datetime(2019, 5, 7, 0, 0)
    """
    path = storage.create_upath(source, storage_options)
    address, options = _gdal_source(path)
    drop_variables = open_options.pop("drop_variables", None)
    options.update(open_options)

    with rasterio.open(address, **options) as src:
        _warn_unread_masks(src)
        metadata = GeoTIFFMetadata.from_reader(src)

        # Avoid one Dask task per narrow strip on full-width blocks.
        block_height, block_width = src.block_shapes[0]
        if chunks == {} and block_width < src.width:
            chunks = {"y": block_height, "x": block_width}

    # ODC supplies both spatial axes when restoring the Dataset grid.
    if metadata.grid.crs is not None and metadata.grid.axis_aligned:
        options.setdefault("parse_coordinates", False)

    # Some filesystem openers return the same file object on each open.
    # Close the metadata reader before rioxarray acquires its lazy handle.
    band_array = _open_band_array(address, chunks=chunks, **options)
    with ExitStack() as handles:
        handles.callback(band_array.close)

        raster = _restore_dataset(band_array, metadata, filename=path.name)
        if drop_variables is not None:
            raster = raster.drop_vars(drop_variables)
        if mask_and_scale:
            raster = raster.gs.mask_and_scale()

        raster.encoding["source"] = str(path.absolute())
        raster.encoding["is_cog"] = metadata.is_cog
        raster.set_close(handles.pop_all().close)

        return cast("Dataset", raster)


def _restore_dataset(
    band_array: xr.DataArray, metadata: GeoTIFFMetadata, *, filename: str
) -> xr.Dataset:
    """Restore one named variable per file band with its own calibration."""
    names = [band.name for band in metadata.bands]
    if len(set(names)) != len(names):
        raise ValueError(
            "GeoTIFF band descriptions must give each variable a unique name"
        )

    labelled = band_array.assign_coords({BAND_DIMENSION: names})
    raster = labelled.to_dataset(dim=BAND_DIMENSION)
    raster.attrs = metadata.dataset_attrs()

    for band in metadata.bands:
        variable = raster[band.name]
        variable.encoding = {"dtype": variable.dtype}
        variable.attrs = band.extra_tags | metadata.band_flags(band)
        if band.scale != 1:
            variable.attrs["scale_factor"] = band.scale
        if band.offset != 0:
            variable.attrs["add_offset"] = band.offset
        variable.gs.nodata = metadata.nodata
        variable.gs.units = band.unit
        variable.gs.center_wavelength = band.center_wavelength
        variable.gs.full_width_half_max = band.full_width_half_max
        check_band_attr_names(variable, variable.attrs)

    raster = metadata.write_time(raster, filename)
    return _restore_grid(raster, metadata.grid)


def _restore_grid(raster: xr.Dataset, grid: GeoBox) -> xr.Dataset:
    """Use the file's affine grid before xarray selects any pixels.

    For a rotated grid ODC supplies 1-D pixel positions. They track the
    selected rows and columns even when GDAL's world coordinates are 2-D.
    rioxarray calls every axis `y` or `x`. ODC names them after the CRS.
    """
    if grid.crs is None:
        return raster

    # GDAL hands back WKT; a CRS with an authority code is named by it.
    if grid.crs.epsg is not None:
        grid = GeoBox(grid.shape, grid.affine, f"EPSG:{grid.crs.epsg}")

    raster = raster.rename(dict(zip(("y", "x"), grid.dimensions, strict=True)))
    return raster.assign_coords(xr_coords(grid))


def _warn_unread_masks(src: DatasetReader) -> None:
    """Report dataset masks that the stored-value reader does not apply."""
    indexes = []
    for index, flags in zip(src.indexes, src.mask_flag_enums, strict=True):
        if MaskFlags.per_dataset in flags:
            indexes.append(index)
    if indexes:
        warnings.warn(
            f"bands {indexes} mark their absent pixels in a mask band, "
            f"which this reader does not read, so every pixel reads as present; "
            f"give them a fill value, or read the mask with rasterio",
            UnreadMaskWarning,
            skip_file_prefixes=tuple(package_paths),
        )


def _open_band_array(address: str, *, chunks: Any, **options: Any) -> xr.DataArray:
    """Open stored values as rioxarray's `(band, y, x)` array.

    Raises:
        ValueError: The file holds subdatasets instead of a single raster.
    """
    # GeoSave reads each band's packing from GDAL, so rioxarray's warning
    # that one array attribute cannot state several scales does not apply.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="(Scales|Offsets) differ")
        opened = rioxarray.open_rasterio(
            address, chunks=chunks, mask_and_scale=False, **options
        )
    if isinstance(opened, xr.DataArray):
        return opened
    for raster in opened if isinstance(opened, list) else [opened]:
        raster.close()
    raise ValueError(f"{address} holds subdatasets; open one by its own URI")


def open_geotiff_metadata(path: UPath) -> GeoTIFFMetadata:
    """Read the header of a saved GeoTIFF or COG without opening its pixel array."""
    address, options = _gdal_source(path)
    with rasterio.open(address, **options) as src:
        if src.driver != "GTiff":
            raise ValueError(f"Expected a GeoTIFF at {path}, found {src.driver}")
        return GeoTIFFMetadata.from_reader(src)


def _gdal_source(path: UPath) -> tuple[str, dict[str, Any]]:
    """Use GDAL's native address or an fsspec opener for a configured filesystem."""
    if path.storage_options or path.protocol not in GDAL_PROTOCOLS:
        return path.path, {"opener": path.fs}
    return hf_to_s3(path), {}


def hf_to_s3(urlpath: URLPath) -> str:
    """Spell a Hugging Face bucket URL as the S3 URL GDAL opens.

    GDAL reads local paths and `s3://`, `gs://`, `az://` and `https://` URLs
    itself. A Hugging Face bucket is reached through its S3 gateway, which
    needs S3 keys and `configure_gdal` pointed at `s3.hf.co` beforehand.

    Args:
        urlpath: Local path or URL of a raster file.

    Returns:
        `s3://<namespace>/<bucket>/<key>` for `hf://buckets/<namespace>/<bucket>/<key>`,
        else the path unchanged.

    Raises:
        ValueError: An `hf://` URL names something other than a bucket.

    Examples:
        >>> hf_to_s3("hf://buckets/me/samples/forest/a.tif")
        's3://me/samples/forest/a.tif'
    """
    protocol, path = split_protocol(str(urlpath))
    if protocol != "hf":
        return str(urlpath)
    if not path.startswith("buckets/"):
        raise ValueError(
            f"{urlpath} is not a Hugging Face bucket; only hf://buckets/ URLs "
            f"are served by the S3 gateway GDAL reads through"
        )
    return f"s3://{path.removeprefix('buckets/')}"
