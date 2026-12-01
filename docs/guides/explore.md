# Explore

Look at rasters, vectors and catalogs on one interactive map, in a notebook or
as a web page you share with your team.

## In a notebook

```python title="Run in a notebook"
import geosave as gs

scene = gs.open_raster("sample-scene.tif")
ndvi = gs.features.ndvi(scene, nir="nir", red="red").rename("ndvi")

explorer = scene.gs.explore(rgb=("red", "green", "blue")) * ndvi.gs.explore()
explorer
```

![The explorer with an image and its NDVI](../assets/explorer-comparison.png)

`*` puts layers on one map. The sidebar switches layers, sets opacity and
contrast, compares two layers side by side and identifies pixel values.
Display settings never change the data.

| Explore | Call |
| --- | --- |
| a raster | `ds.gs.explore(band)`, or `rgb=(r, g, b)` |
| a vector | `gdf.gs.explore(column="class")` |
| a catalog, with its footprints, table and dates | `catalog.stac.explore()` |
| a region | `region.explore()` |

## As a web page

```python title="Starts a server"
explorer.serve(port=5006)
```

`.serve()` opens the same map in a browser tab. Anyone who reaches the address
sees it; pass `address="0.0.0.0"` to listen on the network. In a script,
`.serve()` blocks until Ctrl+C; in a notebook it runs in the background until
`explorer.stop()`.

## Static figures

For a report, `ds.gs.plot()` and `gdf.gs.plot()` return HoloViews figures;
save one with `holoviews.save(figure, "map.png")`.
