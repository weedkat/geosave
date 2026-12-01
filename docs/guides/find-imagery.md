# Find imagery

Search a STAC API by place and date, then load the Items you pick onto a grid
you choose. Needs internet access; Earth Search needs no account.

## Search

```python title="Needs internet access"
import geosave as gs

region = gs.GeoRegion.from_bbox((-121.82, 38.52, -121.79, 38.55), timespan="2025-06")
client = gs.StacClient.element84()
query = gs.StacQuery(collections=["sentinel-2-l2a"], max_items=20).set_region(region)
query = query.set_filter("eo:cloud_cover <= 10")
items = client.search_items(query)
```

`GeoRegion` is a place with an optional timespan, independent of any pixel
grid. `search_items` returns PySTAC Items; `client.search(query)` returns the
same results as a catalog GeoDataFrame you can [explore](explore.md).

| Provider | Client |
| --- | --- |
| Microsoft Planetary Computer | `gs.StacClient.planetary_computer()` |
| Element 84 Earth Search | `gs.StacClient.element84()` |
| Copernicus Data Space | `gs.StacClient.cdse()` |
| Any other STAC API | `gs.StacClient("https://example.org/stac/v1")` |

## Load onto a grid

```python title="Needs internet access"
from odc.geo.geobox import GeoBox

grid = GeoBox.from_bbox(region.extent.boundingbox.to_crs("EPSG:32610"), resolution=10)
scene = gs.stac.load_dataset(
    items, geobox=grid, bands=["red", "nir"], chunks={}, stamps=["raster"],
)
```

The GeoBox fixes CRS, resolution, extent and pixel placement. `chunks={}`
builds lazy reads; pixels are read when you plot, compute or save. Stamps
write metadata from the Items onto the Dataset, such as each band's scale and
offset (`"raster"`); the keys of `gs.stac.stamps.STAMPS` name the built-in ones.

| Option | Effect |
| --- | --- |
| `groupby="solar_day"` | one time step per local solar day, mosaicking adjacent tiles |
| `like=reference` | copy another raster's grid |
| `patch_url=client.patch_url` | sign asset URLs, as Planetary Computer needs |
| `with_properties=["eo:cloud_cover"]` | keep Item properties along `time` |

Every option of `odc.stac.load` is accepted. To keep each band's native grid
instead, use `gs.stac.load_native_datasets(items)`.

## Search a catalog file

A stac-geoparquet file answers the same queries as an API:

```python title="Use your catalog path"
table = gs.stac.StacTable("s3://bucket/catalog.parquet")
found = table.search(query)
```

**Next:** [prepare the imagery](prepare-imagery.md) or [explore it](explore.md).
