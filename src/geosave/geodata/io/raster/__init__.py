"""Read and write raster Datasets and trees with xarray and Rasterio."""

GEOTIFF_SUFFIXES = (".tif", ".tiff")
GDAL_SUFFIXES = (*GEOTIFF_SUFFIXES, ".jp2", ".png", ".jpg", ".jpeg")
NETCDF_SUFFIXES = (".nc", ".nc4", ".cdf")
ZARR_SUFFIXES = (".zarr",)
