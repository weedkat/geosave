# Explore and serve maps

Explore rasters, vectors and catalogs together. Use the same Explorer in a
notebook, serve it to other people in a browser or download a snapshot.
For the first example, put [sample-scene.tif](../assets/sample-scene.tif)
in your working directory. You can also [save a PNG](#static-figures)
without starting a server.

## In a notebook

Leave `explorer` as the last line of the cell. From a Python script, use
[`explorer.serve()`](#serve-a-map-for-your-team) to open a browser instead.

```python
import geosave as gs

scene = gs.open_raster("sample-scene.tif")
ndvi = gs.features.ndvi(scene, nir="nir", red="red").rename("ndvi")

explorer = scene.gs.explore(rgb=("red", "green", "blue")) * ndvi.gs.explore()
explorer
```

![The explorer with an image and its NDVI](../assets/explorer-comparison.png)

`*` puts layers on one map. Select a layer in the sidebar to edit its
style. The eye icon controls visibility independently of selection. To
skip online background tiles, pass `basemap="None"` to the leftmost
`.gs.explore()` call.

### Step through acquisitions

The sample has one date. For a [time series](find-imagery.md#load-sentinel-2-by-region),
select a visible raster with at least two acquisition times. Use the player
below the map to step or play through its dates. Selecting another layer
pauses playback. Every raster keeps its own date, so datasets with different
acquisition schedules can stay visible together.

Click a point to chart the displayed bands of the dated rasters at that
location. The dashed line marks the active raster's acquisition.

### Compare two rasters

1. Select the RGB layer in **Layers**.
2. Choose **ndvi** under **Compare with**. The active raster appears on
   the left, and the other raster appears on the right.
3. Drag the divider to compare the same location. Pan or zoom on either
   side. Visible vector layers appear on both sides.
4. Select either raster in **Layers** to change its style or date. The
   comparison stays in place until you choose **Exit comparison** or
   hide or remove one of the two rasters.

To compare two dates of a single multitemporal Dataset, make a second layer
with independent settings. Both layers use the same source data.

```python title="With series from Find imagery and at least two dates"
viewer = series.gs.explore("B04")
first = viewer.layers[0]
last = first.copy()
last.name = "Last acquisition"
last.time = last.times[-1]

viewer.add(last)
viewer.compare_with(last)
viewer
```

`viewer.visible_rasters()` returns the pair in left-to-right order during
comparison. After `viewer.comparison.clear()`, it returns the visible
rasters in map order.

## Explorer entry points

| Explore | Call |
| --- | --- |
| a raster | `ds.gs.explore(band)`, or `rgb=(r, g, b)` |
| a vector | `gdf.gs.explore()` |
| a catalog's footprints and raster assets | [`catalog.stac.explore()`](#browse-a-published-catalog) |
| a region | `region.explore()` |

## Browse a published catalog

After [saving the sample STAC catalog](catalogs.md#save-the-catalog),
open it in the same working directory.

```python title="After publishing the sample catalog"
import geosave as gs

catalog = gs.open_vector("catalog/items.parquet")
catalog.stac.explore()
```

Click **Raster** to show or hide an Item on its finest grid. The left
checkbox controls the footprint independently. Explorer uses the Item's
STAC common names to show an RGB composite when all three colors are
declared. Otherwise it shows the first band. For classified bands it
restores the published labels and colors.

Showing a whole scene or fitting RGB contrast can read every pixel in
the displayed bands. For a large Item, use `.stac.to_dataset()` to choose
the bands and grid first. Here `iloc[[0]]` keeps the first Item as a
one-row GeoDataFrame and `resolution=20` requests a 20 m preview.

```python title="With the catalog above"
rgb = ("red", "green", "blue")

scene = catalog.iloc[[0]].stac.to_dataset(
    bands=list(rgb),
    resolution=20,
    chunks={"x": 1024, "y": 1024},
    stamps=["raster"],
)

explorer = scene.gs.explore(rgb=rgb)
explorer
```

For a pipeline publication, open `maps/catalog.parquet` and choose the
prediction band, such as `class_id`. Include the `"classification"` stamp
to restore class labels.

## Statistics over features

Which area has higher mean vegetation index? Use the two
[example polygons](read-write.md#vectors) from `output/fields.parquet`
and the sample image. `zonal_stats` takes a Dataset, so wrap the named
NDVI band in one. It projects the polygons onto the raster and weights
each pixel by the fraction covered.

```python title="After writing the example polygons in Read and write"
import geosave as gs

fields = gs.open_vector("output/fields.parquet")
scene = gs.open_raster("sample-scene.tif")
ndvi = gs.features.ndvi(scene, nir="nir", red="red")

stats = fields.gs.zonal_stats(ndvi.to_dataset(name="ndvi"), ["mean"])
summary = fields.join(stats)
summary[["name", "ndvi_mean"]].round(3)
```

```text
    name  ndvi_mean
0  north      0.302
1  south      0.425
```

The southern polygon has the higher mean on this date. Run
`summary.gs.explore()` to see each value in the attribute table.
For a density such as biomass in tonnes per hectare, decode the measurements
first, then use `fields.gs.zonal_stats(biomass, ["sum"], per_area="ha")`
to obtain the total tonnes in each polygon.

## Serve a map for your team

Call `.serve()` on an Explorer to preview the map on your computer.

```python title="Starts a server"
explorer.serve()
```

The default opens `http://localhost:5006/` on the machine running Python.
In a notebook the server runs in the background until you call
`explorer.stop()`. In a script it runs until you press Ctrl+C.

To share the RGB image from the [sample catalog](catalogs.md) on a team
network, run this script on a host that can read the catalog and its
assets. Replace `maps.example.org` with the hostname your viewers use to
reach that machine.

```python title="serve_map.py"
import geosave as gs

catalog = gs.open_vector("catalog/items.parquet")
rgb = ("red", "green", "blue")

scene = catalog.stac.to_dataset(bands=list(rgb), chunks={}, stamps=["raster"])
explorer = scene.gs.explore(rgb=rgb)

explorer.serve(
    title="Davis imagery",
    address="0.0.0.0",
    port=5006,
    websocket_origin="maps.example.org:5006",
    open=False,
)
```

Run `python serve_map.py` and share `http://maps.example.org:5006/` with
people who can reach that address. They only need a browser. The server
reads the data and creates an independent map session for each browser.

- `address` selects where the server listens. `0.0.0.0` listens on all IPv4
  interfaces. Use the machine's hostname in the link you share.
- `websocket_origin` includes the browser's host and port in the allowed
  origins. Keep the hostname and port in sync with the shared link.
- `open=False` keeps the server from opening a browser on its own machine.

This example has no login. Use it on a trusted network and keep the Python
process running while people explore the map.

## Share a snapshot

Use the download button in the Explorer header to save the current map and
legends as an HTML file. A recipient can pan and zoom over the captured
pixels after the server stops. New raster detail and other dates require
the live Explorer. A comparison snapshot fixes the split at its current
geographic position. Basemap tiles require an internet connection.

## Static figures

For a report, `ds.gs.plot()` and `gdf.gs.plot()` return HoloViews figures.
This example writes a PNG in the working directory. A rerun replaces it.

```python
import holoviews as hv

import geosave as gs

scene = gs.open_raster("sample-scene.tif")
figure = scene.gs.plot(rgb=("red", "green", "blue"), title="Davis, June 2025")

hv.save(figure, "davis.png", backend="matplotlib", dpi=140)
```
