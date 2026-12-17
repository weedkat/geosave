# Explore and serve maps

Explore rasters, vectors and catalogs together. Use the same Explorer in a
notebook, serve it to other people in a browser or download a snapshot.
For the first example, put [sample-scene.tif](../assets/sample-scene.tif)
in your working directory. You can also [save a PNG](#static-figures)
without starting a server.

## In a notebook

Leave `explorer` as the last line of the cell. The app fills the notebook
output width and uses the editor’s output height limit, or the viewport
height when the editor supplies no limit. Pass `height=0.8` for 80% of that
height or `height=600` for 600 pixels. When combining maps, set the height
on the leftmost call. Drag the bottom edge to resize the app.

From a Python script, use
[`explorer.serve()`](#serve-a-map-for-your-team) to open a browser instead.

```python
import geosave as gs

scene = gs.open_raster("sample-scene.tif")
ndvi = gs.features.ndvi(scene, nir="nir", red="red").rename("ndvi")

explorer = scene.gs.explore(rgb=("red", "green", "blue")) * ndvi.gs.explore()
explorer
```

![Explorer showing NDVI over the RGB image with the NDVI style controls open](../assets/explorer-ndvi.png)

`*` puts layers on one map. Use the left sidebar to choose the basemap,
select a layer and change its appearance. The eye icon controls visibility
independently of selection. The right sidebar shows **Info** and **Legend**
for the active layer. Inspect an individual Item to see its **Assets**,
or a vector feature to see its **Attributes**.

At high magnification the background stops requesting finer tiles.
You can keep zooming into your own raster. The background may look
pixelated, and coverage varies by location. To skip online tiles, pass
`basemap="None"` to the leftmost `.gs.explore()` call.

### Step through acquisitions

The sample has one date. For a [time series](find-imagery.md#load-sentinel-2-by-region),
select a visible raster with at least two acquisition times. Use the player
in the header to step or play through its dates. Selecting another layer
pauses playback. Every raster keeps its own date, so datasets with different
acquisition schedules can stay visible together.

### Open a Zarr cube

Open a georeferenced xarray Dataset and select a band. For example,
from the `examples` directory after running `02_sources.ipynb`, use
the monthly Sentinel-1 radar backscatter stored by that notebook.

```python title="With the monthly Jakarta store"
import geosave as gs

cube = gs.open_raster("data/jakarta/monthly.zarr")
cube.gs.explore("VV")
```

The player follows the cube's existing time coordinates. If you already
have a georeferenced xarray Dataset, call `cube.gs.explore("VV")` directly.
Keep the store open while exploring. Calendar composites, polygon clipping
and the analysis dialog currently require a catalog raster group.

### Work with multiple layers

Select **ndvi** in **Layers**. Under **Appearance**, lower its opacity to see the RGB image
underneath, or use the eye icon to hide NDVI. Each layer keeps its own
display settings. `explorer.visible_rasters()` returns the visible rasters
in drawing order.

## Explorer entry points

| Explore | Call |
| --- | --- |
| a raster | `ds.gs.explore(band)`, or `rgb=(r, g, b)` |
| a vector | `gdf.gs.explore()` |
| a catalog's footprints | `catalog.gs.explore()` |
| a catalog's raster assets | [`catalog.stac.explore()`](#browse-a-published-catalog) |
| a region | `region.explore()` |

## Browse a published catalog

After [saving the sample STAC catalog](catalogs.md#save-the-catalog),
open it in the same working directory.

```python title="After publishing the sample catalog"
import geosave as gs

catalog = gs.open_vector("catalog/items.parquet")
catalog.stac.explore()
```

Choose **Items** in the data panel. Check a row to add a raster to
**Layers**. Checking more rows from the same collection adds them to the
same group. Clear the last check to remove the group.

Click an **Item ID** to inspect the acquisition in **Info** and the native
grid in **Assets** before loading a raster. Click another cell to zoom to the
footprint. In **Layers**, expand a group and choose an Item to inspect it
without changing time. The target icon beside it moves the map to the
Item's interval and footprint. **Back** returns to the active layer.
For a group, the inspector lists the Items included in the current
interval. Overlap and missing pixels determine which ones supply values.

Choose **Filters** and type directly under each column heading. Rows must
match every active filter. Hiding the inputs keeps the filters active.
Clear the text to remove a condition. **STAC metadata** shows the type
and STAC version. Drag the top of the data panel to resize it. The down
arrow closes it. The table icon beside **Layers** reopens it.

For polygons, open `catalog.gs.explore()` and check the footprints to draw.
Expand the vector layer to inspect or zoom to a checked feature. The tree
previews one page of matching features. Open the table for the full list.
To see both views, use `catalog.stac.explore() * catalog.gs.explore()`.

Explorer uses the Item's STAC common names to show an RGB composite when
all three colors are declared. Otherwise it shows the first band. For classified bands it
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

## Biomass over time

Did biomass increase in Riverbend? This walkthrough follows ten local
Cloud Optimized GeoTIFFs in a STAC catalog and a layer of district
boundaries. The screenshots use fictional districts and measurements.
To follow along with your own data, open a catalog of biomass rasters
and a polygon layer in Explorer.

### Load a catalog as a group

1. In **Items**, check the box at the top of the first column to load all
   ten rasters. You can also check individual rows. Click the arrow beside
   **Biomass** to see the rasters, or double-click the name to rename it.
2. Choose **Riverbend** in **Clip to polygon**. For a larger list, use
   **Districts → Filters** and type `Riverbend` under **name**.
   Only checked features matching the filter are drawn.
   With one visible selection, **Clip to checked** uses that polygon.
   Clearing the filter leaves the clip in place.
3. Step through **Day** in the header. Marks show days with rasters.
   22 August is empty. On 26 August, all three rasters are in the day.
   Expand **Biomass** and select an Item to inspect its acquisition.
   Use its eye icon to exclude a tile from the map and analysis while
   keeping its place in the group.
4. Change **Interval** to **Observation**. Open the group’s **⋮ → Time series**
   and click the two points on 26 August. The mean rises from 85.53 to
   108.75 Mg/ha while coverage falls from 100% to 62.9%. The forest stayed
   the same. The later pass missed the less dense eastern fields.
5. Choose **Show on map** to inspect the selected pass. **Clear clip**
   restores the whole mosaic at the same date.

![The partial second pass on the map with its source in the right sidebar](../assets/explorer-biomass.png)

Hover over a point for its date, density and coverage. Point colours use
the same scale as the map legend. The line connects observations across
dates with no acquisitions. A pass with no valid pixels breaks the line.
2 September has a source
raster with no coverage in Riverbend. Change the clip to **East Bank**
to see the area it did observe. In **Records**, select any row to see
the exact value, coverage, observed hectares and contributing Items.

![Mean biomass density by pass with a gap on 2 September](../assets/explorer-biomass-trend.png)

![The selected pass and its coverage in Records](../assets/explorer-biomass-records.png)

### Choose a time interval

**Day** is the default. **Week** starts on Monday, **Month** on the first
and **Year** on 1 January. All use UTC and include empty intervals.
A prediction spanning several dates contributes once at its start.
**Observation** keeps original pass times and periods. In that mode the
chart gives each pass equal space so you can distinguish nearby passes.

**First valid** and **Last valid** choose the earliest or latest valid
observation at each pixel. For continuous bands, **Mean** and **Median**
combine valid observations per pixel. Try **Month → Mean** over Riverbend.
The August and September means are 87.04 and 77.21 Mg/ha. A monthly result
comes from measuring the composite across the polygon. Averaging the
individual district means would weight missing areas differently.

### Group your own Items

Prepare a subset of the GeoDataFrame in Python if you already know which
Items you need. Supply separate named tables to compare subsets of the
same collection. Each table keeps its own checked rows and map settings.

```python title="With a catalog containing pass_id and a district table"
august = catalog[catalog["pass_id"].isin(["A01", "A02", "A03"])]
september = catalog[catalog["pass_id"].isin(["A04", "A05", "A06"])]
viewer = gs.Explorer(
    catalogs={"August": august, "September": september},
    tables={"Districts": districts},
)
viewer
```

Each collection in each table gets its own group. The name comes from the
STAC GeoParquet collection title or ID. Without a collection, Explorer uses
the table name. In an unnamed **Items** table it uses **Classification**
for flagged rasters and **Raster** otherwise. Double-click to rename.
To select all matches, start with an empty selection, filter the table
and check the box in the header. This includes matches on other pages.
Filtering alone leaves the group intact. In a vector table, filters also
limit which checked features appear on the map.

Groups require the same bands, declared units, class definitions and aligned
north-up pixels in one CRS. An individual multi-resolution Item opens as
a preview on its finest grid. It cannot be combined for analysis. Explorer
uses a shared pass ID such as `pass_id` to mosaic instants within the same UTC day. Otherwise it matches exact times.
Prediction intervals must have identical starts and ends to form one observation.
The group keeps the original lazy cube. Scale and offset are decoded, declared
nodata and nonfinite values are masked, and valid zeros remain valid. The
first valid pixel per band in original catalog order wins each overlap.

**Mean density** weights each valid source pixel by its area inside the
polygon. **Coverage** divides observed area by the entire polygon area,
including any part beyond the raster. A gap has zero coverage and a
missing mean. These measures are independent of zoom and colour settings.
Select a continuous density band with declared units such as `Mg/ha`,
`t/ha` or `kg/m²`. The values remain in that unit. For total biomass,
see [Statistics over features](#statistics-over-features).

The analysis reads the polygon's bounding window one observation at a
time. It uses planar area on metre grids and spherical cell areas on
geographic grids. For accurate hectares, use a suitable local equal-area
grid.

## Class area over time

For a catalog of classified rasters, check the Items to compare and choose
**⋮ → Class area over time** beside the group. Choose a class such as
**Trees**. The line uses the class colour from the map legend. Hover over
a point to read its date, hectares and coverage. Click it to visit its
interval. **Records** shows the class share of observed
area, coverage and source Items. Switching classes reuses the measurements.

The chart uses the current interval and first or last valid composite.
It counts each pixel once, including fractional coverage at polygon edges.
Choose **Clip to polygon** first to limit the analysis. Without a clip the
chart reads the full grid for each interval, which can be costly for a
large collection.

A zero means the region has observations but the class is absent. A gap
means there are no valid observations. Check coverage before interpreting
a change in area. Class code zero is valid when the legend defines it.
This chart requires one declared class per pixel. Overlapping bit flags
can describe several conditions at once and need a different calculation.

## Statistics over features

Which area has higher mean vegetation index? Use the two
[example polygons](read-write.md#vectors) from `output/fields.parquet`
and the sample image. Pass a single band or a Dataset to `zonal_stats`.
It projects the polygons onto the raster and weights each pixel by the
fraction covered.

```python title="After writing the example polygons in Read and write"
import geosave as gs

fields = gs.open_vector("output/fields.parquet")
scene = gs.open_raster("sample-scene.tif")
ndvi = gs.features.ndvi(scene, nir="nir", red="red").rename("ndvi")

stats = fields.gs.zonal_stats(ndvi, ["mean"])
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
the live Explorer. Basemap tiles require an internet connection.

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
