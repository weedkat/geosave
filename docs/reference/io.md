# gs.io

Use the top-level [openers](geosave.md#geosave.open_raster) for automatic
format selection. For a specific format, these functions accept the file
path directly on read and the object followed by the destination on write.

| Format | Read | Write |
| --- | --- | --- |
| GeoTIFF and COG | [`open_geotiff`](#geosave.geodata.io.open_geotiff) | [`image.gs.to_geotiff`](accessors.md#geosave.geodata.raster.xarray.dataset.GSDatasetAccessor.to_geotiff) · [`image.gs.to_cog`](accessors.md#geosave.geodata.raster.xarray.dataset.GSDatasetAccessor.to_cog) |
| Zarr | [`open_zarr`](#geosave.geodata.io.open_zarr) · [`open_zarr_tree`](#geosave.geodata.io.open_zarr_tree) | [`write_zarr`](#geosave.geodata.io.write_zarr) · [`write_zarr_tree`](#geosave.geodata.io.write_zarr_tree) · [`write_zarr_region`](#geosave.geodata.io.write_zarr_region) |
| NetCDF | [`open_netcdf`](#geosave.geodata.io.open_netcdf) · [`open_netcdf_tree`](#geosave.geodata.io.open_netcdf_tree) | [`write_netcdf`](#geosave.geodata.io.write_netcdf) · [`write_netcdf_tree`](#geosave.geodata.io.write_netcdf_tree) |
| CSV and Parquet tables | `open_csv` · `open_parquet` | — |
| GeoParquet | [`open_geoparquet`](#geosave.geodata.io.open_geoparquet) | [`write_geoparquet`](#geosave.geodata.io.write_geoparquet) · [`write_stac_geoparquet`](#geosave.geodata.io.write_stac_geoparquet) |
| GeoJSON | [`open_geojson`](#geosave.geodata.io.open_geojson) | [`write_geojson`](#geosave.geodata.io.write_geojson) |
| GeoPackage | [`open_geopackage`](#geosave.geodata.io.open_geopackage) | [`write_geopackage`](#geosave.geodata.io.write_geopackage) |

For example, [save selected bands](../guides/read-write.md#save-selected-bands)
with `image.gs.to_cog("scene.tif")`. For compression, tile size and
overview options, see [shared TIFF options](#geosave.geodata.io.SharedTIFFWriteOptions)
and [COG options](#geosave.geodata.io.COGWriteOptions).

::: geosave.geodata.io
    options:
      show_root_heading: false
      show_submodules: false
