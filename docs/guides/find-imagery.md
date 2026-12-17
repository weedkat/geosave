# Find imagery

To get Sentinel-2 imagery, start with the product below. To inspect
each observation or choose a different collection, [search a STAC API](#search).
Each STAC Item describes an observation and links to its files. Both
examples use Earth Search and need internet access. For offline work,
[open the sample file](read-write.md#rasters).

## Load Sentinel-2 by region

Use the same area near Davis, California, as [First map](../get-started/quickstart.md).
`GeoRegion.from_bbox` takes WGS84 degrees in `(west, south, east, north)`
order or an ODC `BoundingBox` carrying its own CRS.

```python
import geosave as gs

region = gs.GeoRegion.from_bbox((-121.82, 38.52, -121.79, 38.55), timespan="2025-06")
product = gs.products.Sentinel2L2A(
    bands=["B04", "B03", "B02", "B08", "SCL"],
    provider=gs.products.Sentinel2Provider.element84,
    filter="eo:cloud_cover <= 20",
)
```

```python title="Needs internet access"
series = product.load(region)
print(series.sizes, series.gs.crs_name)
print(series["SCL"].gs.flags.class_map)
```

Each variable has dimensions `(time, y, x)` on a 10 m grid.
The [product](../reference/products.md) handles
provider band names, reflectance scale and offset, and the scene
classification layer (SCL). It reads catalog metadata now and leaves the
pixels lazy. An empty search raises `ValueError`. Widen the date range or
relax the cloud filter if needed.

If a Sentinel-2 tile has been reprocessed, you can
[choose a processing baseline](../reference/products.md#choose-a-sentinel-2-processing-version).

The cloud filter applies to a whole tile. To exclude clouds in your area,
[mask individual pixels and make a monthly composite](prepare-imagery.md#indices-and-masks).
To inspect one acquisition, use the product's band names in the same NDVI
calculation as First map.

```python title="Uses the series loaded above"
first = series.isel(time=0)
ndvi = gs.features.ndvi(first, nir="B08", red="B04")
ndvi.gs.plot(cmap="YlGn", clim=(-0.2, 0.9))
```

## Change the area or dates

`"2025-06"` covers all of June, including the last microsecond of June 30.
A string interval such as `"2025-05/2025-06"` includes both months.
Timestamps accept up to six fractional digits. For a single instant, pass
the same datetime twice. `set_time` leaves the original region unchanged.

```python
from datetime import datetime

instant = datetime.fromisoformat("2025-06-27T19:04:15Z")

acquisition = region.set_time((instant, instant))
timeless = region.set_time(None)
```

To search within your own boundary, use
`gs.GeoRegion.from_geometry(gs.open_vector("area.geojson"), timespan="2025-06")`.
For a region crossing the antimeridian, split the search at 180° longitude.
Use one box ending at 180° and another starting at −180°. A single WGS84
box with west greater than east raises `ValueError`.

Alternatively, look up a place by name. Inspect the matches before using
an outline. A place mapped as a node can have just a point.

```python title="Optional place lookup, needs internet access"
places = gs.search_places("Davis, California")
places
```

If the first result is the area you want, use
`places.iloc[0].gs.region.set_time("2025-06")` as your region.

## Search

Use this route when you want to inspect Item IDs and asset names before
loading pixels. You can run it independently of the product example.

```python
import geosave as gs

region = gs.GeoRegion.from_bbox((-121.82, 38.52, -121.79, 38.55), timespan="2025-06")
client = gs.stac.StacClient.element84()

query = gs.stac.StacQuery(collections=["sentinel-2-c1-l2a"], max_items=20).set_region(region)
query = query.and_filter("eo:cloud_cover <= 10")
```

`set_region` takes the region's full timespan. A timeless region clears
an existing date filter. Each `and_filter` adds a condition. Items must
satisfy every condition.

```python title="Needs internet access"
items = client.search_items(query)
if not items:
    raise ValueError("No matching Items. Try more dates or a higher cloud limit.")

print(len(items), items[0].id)
print(sorted(items[0].assets))
```

`search_items` returns a list of PySTAC Items. Use `client.search(query)`
instead for a catalog GeoDataFrame you can [explore](explore.md).
When changing providers, check `client.collections()` and the first Item's
asset names. Both can differ between catalogs.

| Provider | Client |
| --- | --- |
| Microsoft Planetary Computer | `gs.stac.StacClient.planetary_computer()` |
| Element 84 Earth Search | `gs.stac.StacClient.element84()` |
| Copernicus Data Space | `gs.stac.StacClient.cdse()` |
| Any other STAC API | `gs.stac.StacClient("https://example.org/stac/v1")` |

## Load onto a grid

```python title="Needs internet access"
from odc.geo.geobox import GeoBox

grid = GeoBox.from_geopolygon(region.extent, crs="EPSG:32610", resolution=10)

scene = gs.stac.load_dataset(
    items, geobox=grid, bands=["red", "nir"], chunks={}, stamps=["raster"],
)
print(scene.gs.variable_names, scene.sizes)
```

The GeoBox fixes CRS, resolution, extent and pixel placement. With `chunks={}`,
pixels are read when you plot, compute or save. Choose a local projected
CRS for your own area or use an existing raster's `reference.gs.geobox`.

GeoSave reads `data_type` and `nodata` from `raster:bands` or from STAC 1.1
assets and their `bands` entries. A band can override its asset's defaults.
The `dtype` and `nodata` load options select the output type and fill value.

The optional `"raster"` stamp adds each band's declared scale and offset.
Call `scene.gs.mask_and_scale()` to decode the stored values. See
`gs.stac.stamps.STAMPS` for the built-in stamps.

For Sentinel-2 reflectance, use `product.load(region, items=items, geobox=grid)`
with the Earth Search product above. The product also handles missing
catalog declarations and accounts for an offset the provider may have
already applied to the pixels. Direct STAC loading uses the published
metadata and your `stac_cfg` settings.

| Option | Effect |
| --- | --- |
| `groupby="solar_day"` | one time step per local solar day, mosaicking adjacent Items |
| `like=reference` | copy another raster's grid in place of `geobox=` |
| `patch_url=client.patch_url` | sign asset URLs for Planetary Computer or Copernicus Data Space |
| `with_properties=["eo:cloud_cover"]` | load a variable along `time`. Add `"properties"` to `stamps` to make it a [marked coordinate](../concepts/metadata.md#stac-properties). |

ODC uses the first Item to choose the output bands. A band that appears only
in later Items can be omitted. Within a collection, ODC also reuses the
mapping from band names to asset positions. If two files store `red` at
different positions, load the layouts separately to avoid reading the wrong
pixels. GeoSave does not check for layout changes.
Use `bands="visual.1"` only when you want the first band of the `visual`
asset regardless of its colour.

## Load bands at their native resolutions

Use `load_tree` to keep the [Sentinel-2 product](#load-sentinel-2-by-region)'s
reflectance at 10 m and SCL at 20 m. Each leaf is a regional mosaic with
its own coordinates and product metadata.

```python title="Uses the product above and needs internet access"
tree = product.load_tree(region)

for leaf in tree.leaves:
    print(leaf.name, leaf.gs.geobox.resolution, list(leaf.data_vars))
```

For [Items from a search](#search), use the provider's band names.
Inspect one representative Item to see how the bands will be grouped.

```python title="Uses the Items from the search above"
bands = ["red", "swir16"]
print(gs.stac.group_native_bands(items[0], bands))

tree = gs.stac.load_native(
    items, bands=bands, geopolygon=region.extent, chunks={}
)

red = tree["grid_0"].to_dataset()
```

The first Item defines the source CRS and resolution for each band.
Use Items with the same layout across dates and tiles. ODC mosaics the
Items in each group and may resample pixels if their origins differ.
Use `gs.stac.load_dataset(items, geobox=grid)` to put every band on one grid.

## Search a catalog file

After you [publish the sample catalog](catalogs.md#save-the-catalog), look
up its Item by ID. This search reads the local STAC GeoParquet index.

```python title="Uses catalog/items.parquet from Publish data as STAC"
import geosave as gs

table = gs.stac.StacTable("catalog/items.parquet")
found = table.search({"ids": ["davis-20250627"]})
found["id"].tolist()
```

```text
['davis-20250627']
```

For a table with named collections, check `table.collections()` and pass a
matching `gs.stac.StacQuery` to `table.search`. To load a selection, use
[`found.stac.to_dataset(...)`](catalogs.md#reopen-and-check-the-data).
