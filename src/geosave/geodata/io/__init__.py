"""Readers and writers per format, reached as `gs.io`, with their option types.

`gs.open_raster`, `gs.open_raster_tree` and `gs.open_vector` choose a reader
by suffix; use a format's own function, such as `gs.io.write_cog`, for a known
format. STAC Items load through `gs.stac`.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .raster.geotiff import (
    COGWriteOptions,
    GeoTIFFOpenOptions,
    GeoTIFFWriteOptions,
    GTiffWriteOptions,
    open_geotiff,
    write_cog,
    write_geotiff,
)
from .raster.netcdf import (
    NetCDFOpenOptions,
    NetCDFWriteOptions,
    open_netcdf,
    open_netcdf_tree,
    write_netcdf,
    write_netcdf_tree,
)
from .raster.zarr import (
    ZarrOpenOptions,
    ZarrWriteOptions,
    create_zarr,
    open_zarr,
    open_zarr_tree,
    write_zarr,
    write_zarr_region,
    write_zarr_tree,
)
from .vector.geoparquet import (
    GeoParquetOpenOptions,
    GeoParquetWriteOptions,
    open_geoparquet,
    write_geoparquet,
)
from .vector.ogr import (
    OGROpenOptions,
    OGRWriteOptions,
    open_geojson,
    open_geopackage,
    write_geojson,
    write_geopackage,
)

if TYPE_CHECKING:
    from .vector.stac_geoparquet import write_stac_geoparquet


def __getattr__(name: str) -> Any:
    # stac_geoparquet imports the STAC package, which imports this one.
    if name == "write_stac_geoparquet":
        return getattr(import_module(f"{__name__}.vector.stac_geoparquet"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})


__all__ = [
    "open_geotiff",
    "write_geotiff",
    "write_cog",
    "open_zarr",
    "open_zarr_tree",
    "write_zarr",
    "write_zarr_tree",
    "create_zarr",
    "write_zarr_region",
    "open_netcdf",
    "open_netcdf_tree",
    "write_netcdf",
    "write_netcdf_tree",
    "open_geojson",
    "write_geojson",
    "open_geopackage",
    "write_geopackage",
    "open_geoparquet",
    "write_geoparquet",
    "write_stac_geoparquet",
    "COGWriteOptions",
    "GTiffWriteOptions",
    "GeoTIFFOpenOptions",
    "GeoTIFFWriteOptions",
    "NetCDFOpenOptions",
    "NetCDFWriteOptions",
    "ZarrOpenOptions",
    "ZarrWriteOptions",
    "OGROpenOptions",
    "OGRWriteOptions",
    "GeoParquetOpenOptions",
    "GeoParquetWriteOptions",
]
