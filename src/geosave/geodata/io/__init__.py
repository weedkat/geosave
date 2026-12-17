"""Readers and writers per format, reached as `gs.io`, with their option types.

`gs.open_raster`, `gs.open_raster_tree` and `gs.open_vector` choose a reader
by suffix. For a known format, call its reader directly, such as
`gs.io.open_geotiff`. Load STAC Items with `gs.stac.load_dataset`.
"""

from typing import TYPE_CHECKING, Any

from geosave.geodata.io.gdal_env import configure_gdal
from geosave.geodata.raster.io.geotiff import (
    COGWriteOptions,
    GeoTIFFOpenOptions,
    GTiffWriteOptions,
    SharedTIFFWriteOptions,
    open_geotiff,
    write_cog,
    write_geotiff,
)
from geosave.geodata.raster.io.netcdf import (
    NetCDFOpenOptions,
    NetCDFTreeWriteOptions,
    NetCDFWriteOptions,
    open_netcdf,
    open_netcdf_tree,
    write_netcdf,
    write_netcdf_tree,
)
from geosave.geodata.raster.io.zarr import (
    ZarrOpenOptions,
    ZarrWriteOptions,
    create_zarr,
    open_zarr,
    open_zarr_tree,
    write_zarr,
    write_zarr_region,
    write_zarr_tree,
)
from geosave.geodata.vector.io.geoparquet import (
    GeoParquetOpenOptions,
    GeoParquetWriteOptions,
    StacGeoParquetWriteOptions,
    open_geoparquet,
    write_geoparquet,
)
from geosave.geodata.vector.io.ogr import (
    OGROpenOptions,
    OGRWriteOptions,
    open_geojson,
    open_geopackage,
    write_geojson,
    write_geopackage,
)

if TYPE_CHECKING:
    from geosave.geodata.vector.io.stac_geoparquet import write_stac_geoparquet


def __getattr__(name: str) -> Any:
    # Keep STAC dependencies unloaded when importing the other readers and writers.
    if name == "write_stac_geoparquet":
        from geosave.geodata.vector.io.stac_geoparquet import write_stac_geoparquet

        return write_stac_geoparquet

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})


__all__ = [
    "configure_gdal",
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
    "SharedTIFFWriteOptions",
    "NetCDFOpenOptions",
    "NetCDFTreeWriteOptions",
    "NetCDFWriteOptions",
    "ZarrOpenOptions",
    "ZarrWriteOptions",
    "OGROpenOptions",
    "OGRWriteOptions",
    "GeoParquetOpenOptions",
    "GeoParquetWriteOptions",
    "StacGeoParquetWriteOptions",
]
