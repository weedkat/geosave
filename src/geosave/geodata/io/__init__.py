"""Readers and writers per format, reached as `gs.io`, with their option types.

`gs.open_raster`, `gs.open_raster_tree`, `gs.open_vector` and `gs.open_table` choose a reader
by suffix. For a known format, call its reader directly, such as
`gs.io.open_geotiff`. Load STAC Items with `gs.stac.load_dataset`.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .gdal_env import configure_gdal

if TYPE_CHECKING:
    from .raster.netcdf import (
        NetCDFOpenOptions,
        NetCDFTreeWriteOptions,
        NetCDFWriteOptions,
        open_netcdf,
        open_netcdf_tree,
        write_netcdf,
        write_netcdf_tree,
    )
    from .raster.rasterio import (
        COGWriteOptions,
        GeoTIFFOpenOptions,
        GTiffWriteOptions,
        SharedTIFFWriteOptions,
        open_geotiff,
        write_cog,
        write_geotiff,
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
        StacGeoParquetWriteOptions,
        open_geoparquet,
        write_geoparquet,
        write_stac_geoparquet,
    )
    from .vector.ogr import (
        OGROpenOptions,
        OGRWriteOptions,
        open_geojson,
        open_geopackage,
        write_geojson,
        write_geopackage,
    )
    from .table import open_csv, open_parquet

# Storage is shared by all formats and can be imported without loading a reader.
_LAZY = {
    "NetCDFOpenOptions": ".raster.netcdf",
    "NetCDFTreeWriteOptions": ".raster.netcdf",
    "NetCDFWriteOptions": ".raster.netcdf",
    "open_netcdf": ".raster.netcdf",
    "open_netcdf_tree": ".raster.netcdf",
    "write_netcdf": ".raster.netcdf",
    "write_netcdf_tree": ".raster.netcdf",
    "COGWriteOptions": ".raster.rasterio",
    "GeoTIFFOpenOptions": ".raster.rasterio",
    "GTiffWriteOptions": ".raster.rasterio",
    "SharedTIFFWriteOptions": ".raster.rasterio",
    "open_geotiff": ".raster.rasterio",
    "write_cog": ".raster.rasterio",
    "write_geotiff": ".raster.rasterio",
    "ZarrOpenOptions": ".raster.zarr",
    "ZarrWriteOptions": ".raster.zarr",
    "create_zarr": ".raster.zarr",
    "open_zarr": ".raster.zarr",
    "open_zarr_tree": ".raster.zarr",
    "write_zarr": ".raster.zarr",
    "write_zarr_region": ".raster.zarr",
    "write_zarr_tree": ".raster.zarr",
    "open_csv": ".table",
    "open_parquet": ".table",
    "GeoParquetOpenOptions": ".vector.geoparquet",
    "GeoParquetWriteOptions": ".vector.geoparquet",
    "open_geoparquet": ".vector.geoparquet",
    "write_geoparquet": ".vector.geoparquet",
    "OGROpenOptions": ".vector.ogr",
    "OGRWriteOptions": ".vector.ogr",
    "open_geojson": ".vector.ogr",
    "open_geopackage": ".vector.ogr",
    "write_geojson": ".vector.ogr",
    "write_geopackage": ".vector.ogr",
    "StacGeoParquetWriteOptions": ".vector.geoparquet",
    "write_stac_geoparquet": ".vector.geoparquet",
}


def __getattr__(name: str) -> Any:
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(_LAZY[name], __name__), name)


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
    "open_csv",
    "open_parquet",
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
