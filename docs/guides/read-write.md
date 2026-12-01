# Read and write

Open any raster or vector by path, save it in the format that suits its use,
on local disk or in cloud storage.

## Rasters

```python
from pathlib import Path

import geosave as gs

Path("output").mkdir(exist_ok=True)
scene = gs.open_raster("sample-scene.tif")
image = scene[["red", "nir"]]

cog = gs.io.write_cog(image, "output/scene.tif", overwrite=True)
store = image.gs.to_zarr("output/scene.zarr")
reopened = gs.open_raster(store)
list(reopened.data_vars)
```

```text
['red', 'nir']
```

Writers keep band names, grid, nodata, scaling and time. They refuse an
existing destination unless `overwrite=True`, and return the written path.

| Use | Format | Write |
| --- | --- | --- |
| share with GIS tools, read windows remotely | Cloud Optimized GeoTIFF | `gs.io.write_cog(ds, path)` |
| chunked arrays, time series, raster trees | Zarr | `ds.gs.to_zarr(path)` |
| one self-contained scientific file | NetCDF | `ds.gs.to_netcdf(path)` |

`gs.open_raster` returns one Dataset; `gs.open_raster_tree` returns a DataTree
from a Zarr or NetCDF file with groups.

## Vectors

```python
import geopandas as gpd
from shapely.geometry import box

fields = gpd.GeoDataFrame(
    {"name": ["north", "south"]},
    geometry=[box(-121.81, 38.53, -121.80, 38.54), box(-121.81, 38.52, -121.80, 38.53)],
    crs="EPSG:4326",
)
path = fields.gs.to_geoparquet("output/fields.parquet", overwrite=True)
gs.open_vector(path)["name"].tolist()
```

```text
['north', 'south']
```

`gs.open_vector` reads GeoParquet, GeoJSON and GeoPackage by suffix;
`.gs.to_geojson` and `.gs.to_geopackage` write the others.

## Cloud storage

Every path argument also accepts a URL. Credentials come from the usual
environment, or from `storage_options`:

```python title="Needs credentials for your bucket"
scene = gs.open_raster("s3://bucket/scene.tif")
image.gs.to_zarr("gs://bucket/scene.zarr", storage_options={"token": "cloud"})
gs.open_raster("hf://datasets/org/imagery/scene.tif")
```

`s3://` and `gs://` need the `cloud` extra. `gs.configure_gdal` sets GDAL
options for remote GeoTIFF reads, such as request retries.
