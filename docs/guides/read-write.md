# Read and write

Choose the opener by what the file contains. GeoSave picks the reader from
the path's suffix. Each call opens one path.

| I have | Call | Result |
| --- | --- | --- |
| A GeoTIFF, image, Zarr store or NetCDF file | [`gs.open_raster(path)`](#rasters) | xarray Dataset |
| Several groups in a Zarr store or NetCDF file | `gs.open_raster_tree(path)` | xarray [DataTree](../concepts/data-model.md#raster-trees) |
| GeoParquet, GeoJSON or GeoPackage | [`gs.open_vector(path)`](#vectors) | GeoPandas GeoDataFrame |
| CSV or Parquet without geometry, such as a [training table](training-data.md#build-the-table) | `gs.open_table(path)` | pandas DataFrame |

## Rasters

Save [sample-scene.tif](../assets/sample-scene.tif) in your working
directory or replace the path with your file. Inspect its band names
before selecting any. This reads the grid and metadata and leaves the
[pixel values lazy](../concepts/lazy.md).

```python
import geosave as gs

scene = gs.open_raster("sample-scene.tif")
scene.gs.spatial_vars, scene.gs.crs.epsg
```

```text
(('red', 'green', 'blue', 'nir'), 32610)
```

### Save selected bands

Keep the two bands needed for NDVI. The double brackets select a Dataset.
Each spatial variable becomes one band, in the order you select them.
For one band, use `scene["red"].gs.to_cog("output/red.tif")`.
These examples replace their own files in `output/` on rerun.

```python
image = scene[["red", "nir"]]

cog = image.gs.to_cog("output/scene.tif", overwrite=True)
with gs.open_raster(cog) as saved:
    assert saved.gs.geobox == scene.gs.geobox
    assert saved.gs.spatial_vars == ("red", "nir")
    assert saved["red"].gs.nodata == scene["red"].gs.nodata
```

The writer returns the output path. By default it raises `FileExistsError`
if the destination exists. Use a separate destination while a lazy source
is open. A `with` block closes the file on exit, so compute any pixels you
need from it inside the block.

### Choose a raster format

| Use | Format | Write |
| --- | --- | --- |
| One observation for GIS tools or remote window reads | Cloud Optimized GeoTIFF | `image.gs.to_cog("scene.tif")` |
| Time series or chunked arrays | Zarr | `image.gs.to_zarr("scene.zarr")` |
| One self-contained scientific file | NetCDF | `image.gs.to_netcdf("scene.nc")` |

Zarr and NetCDF keep the full Dataset, including nonspatial variables
such as `cloud_cover(time)`. GeoTIFF and COG write only spatial variables.
Select one date with `series.isel(time=0)` and select any extra dimensions,
such as depth, before writing a GeoTIFF.
Use [STAC publication](catalogs.md#publish-a-time-series) to write a
searchable collection of GeoTIFFs.

```python
store = image.gs.to_zarr("output/scene.zarr", overwrite=True)

with gs.open_raster(store) as reopened:
    assert tuple(reopened.data_vars) == tuple(image.data_vars)
    assert reopened.gs.geobox == image.gs.geobox
```

Use `gs.open_raster(path, group="image")` to open just the `image` group
of a hierarchical store. A JPEG 2000, PNG or JPEG without georeferencing opens
on a pixel grid without a CRS
([grids](../concepts/grids.md#a-grid-without-a-crs)).

### Handle scale and missing pixels

By default GeoSave opens stored values. Pass `mask_and_scale=True` to
`gs.open_raster` or `gs.open_raster_tree` to mask missing values and apply
scale and offset. You can also
[decode after opening](../concepts/metadata.md#declaring-and-decoding-values)
with `scene.gs.mask_and_scale()`. Apply any `valid_range` limits explicitly.

GeoSave reads each GeoTIFF band's scale, offset and units separately.
A GeoTIFF uses one nodata code for all bands. If a source uses several
missing codes, choose a single unused code and map all missing pixels to
it before writing.

GeoSave writes units separately for each GeoTIFF or COG band. The bands must
share a dtype, CF packing, flags and [storage encoding](../concepts/data-model.md#validation).
Keep imagery and class IDs in [separate files](catalogs.md#publish-a-time-series).

For Zarr and NetCDF, `encoding=` maps stored variable names to replacement
settings. For example, `encoding={"red": {"zlib": True}}` enables NetCDF
compression for `red` in every group that contains it. An unknown name raises
`KeyError` before the writer opens the destination.

If you specify only `chunks` for a decoded Zarr band, it stays floating
point. To repack it, include the dtype, scale, offset and fill code.

GeoSave uses the stored nodata code for the Zarr array's `fill_value` so
GDAL and CF readers agree on missing pixels. For example, repacking a band
with `_FillValue=65535` keeps a stored zero valid. Set `fill_value`
separately only if you intend to override the value GDAL uses.

For spatial tiles, pass only the spatial variables to `gs.io.create_zarr`
and `gs.io.write_zarr_region`. GeoSave uses the first tile's current dtypes,
attributes and time coordinates. Use packed tiles to store digital numbers
or decoded tiles to store measurements. Pass each tile to
`gs.io.write_zarr_region` with the same packing, dtypes and dates in the
same order. Unwritten areas read as the array's fill value.

!!! warning "Separate mask bands"
    If a GeoTIFF marks absent pixels in a separate GDAL mask,
    GeoSave emits `UnreadMaskWarning` and leaves that mask unapplied. Apply the
    mask with rasterio or convert masked pixels to a declared nodata value first.

## Vectors

Write two example polygons within the sample scene, then read them back.
For an existing layer, start with `fields = gs.open_vector("fields.geojson")`.

```python
import geopandas as gpd
from shapely.geometry import box

import geosave as gs

fields = gpd.GeoDataFrame(
    {"name": ["north", "south"]},
    geometry=[box(-121.81, 38.53, -121.80, 38.54), box(-121.81, 38.52, -121.80, 38.53)],
    crs="EPSG:4326",
)

path = fields.gs.to_geoparquet("output/fields.parquet", overwrite=True)
saved_fields = gs.open_vector(path)
saved_fields["name"].tolist()
```

```text
['north', 'south']
```

Use `.gs.to_geojson` or `.gs.to_geopackage` for the other formats.
GeoSave writes a single layer per GeoPackage. **Passing `overwrite=True`
replaces the entire file, including other layers.** To read one layer
from a multi-layer file, use `gs.open_vector("survey.gpkg", layer="fields")`.

For a [STAC catalog](catalogs.md#save-the-catalog), use
`catalog.stac.to_geoparquet(...)` to retain the STAC metadata.
Next, [measure NDVI in each polygon](explore.md#statistics-over-features).

## Cloud storage

Install the [`cloud` extra](../get-started/install.md#extras) for the S3
and Google Cloud Storage filesystems. Replace the example bucket names.
Credentials come from your environment or the backend's `storage_options`.

```python title="Needs credentials for your bucket"
import geosave as gs

scene = gs.open_raster("s3://bucket/scene.tif")
scene.gs.to_zarr("gs://bucket/scene.zarr", storage_options={"token": "cloud"})
```

For a Hugging Face dataset, install `huggingface-hub` and use a path such
as `hf://datasets/org/imagery/scene.tif`. `gs.io.configure_gdal` sets options
for remote GeoTIFF reads, such as request retries. See the
[reader and writer options](../reference/io.md).
