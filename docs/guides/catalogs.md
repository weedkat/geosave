# Catalogs

Publish rasters as Cloud Optimized GeoTIFFs with STAC Items, index them in a
stac-geoparquet table, and load them back on any grid. Any STAC or GIS tool
reads the files and the table.

## Publish an observation

```python
import geosave as gs

scene = gs.open_raster("sample-scene.tif")
item = scene.gs.publish_item("catalog/assets", id="20250627", overwrite=True)
list(item.assets)
```

```text
['red', 'green', 'blue', 'nir']
```

`publish_item` writes one COG per band under `catalog/assets/20250627/` and
returns a PySTAC Item with its footprint, time, grid, data type, nodata and
scaling. Group bands into one file with
`assets={"visual": ["red", "green", "blue"], "nir": ["nir"]}`.

A product on another grid joins the same Item:

```python
ndvi = gs.features.ndvi(scene, nir="nir", red="red").rename("ndvi").to_dataset()
ndvi_20m = ndvi.gs.reproject(scene.gs.geobox.zoom_out(2), resampling="average")
item = gs.stac.publish_item(item, assets={"ndvi_20m": ndvi_20m}, root="catalog/assets")
```

## Index Items in a catalog

```python
catalog = gs.stac.create_catalog([item])
path = catalog.stac.to_geoparquet("catalog/items.parquet", overwrite=True)
```

The catalog is a GeoDataFrame with one row per Item; select rows with
ordinary GeoPandas operations. `gs.stac.concat_catalogs` joins several.

## Load from a catalog

```python
rows = gs.open_vector(path)
loaded = rows.stac.to_dataset(geobox=scene.gs.geobox, chunks={})
sorted(loaded.data_vars)
```

```text
['blue', 'green', 'ndvi_20m', 'nir', 'red']
```

The grid you pass decides where every asset lands, so the 20 m product is read
onto the 10 m grid. `rows.stac.explore()` shows the footprints on a map.
