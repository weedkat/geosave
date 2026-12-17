# Data model

Importing `geosave` adds `.gs` and `.stac` accessors to native Python
data structures. For example, `gs.open_raster(path)` returns an xarray
Dataset. Use `image["red"]` to select a band and `image.gs.geobox` to
read the grid.

## Rasters as labelled arrays

A raster's pixels sit on a labelled grid. In an xarray `Dataset`, the
variables can hold NumPy arrays or lazy Dask arrays.

| Part | Holds |
| --- | --- |
| `coords` | spatial axes place pixels on a [grid](grids.md), and `time` dates the observations |
| `data_vars` | the arrays, one per band, each using the dimensions it needs |
| `attrs` | metadata about the values, such as their scale factor or nodata |

The [sample scene](../assets/sample-scene.tif) holds four bands on the
same grid. A single name selects a DataArray. A list of names selects
a Dataset, even if the list has just one name.

```python
import geosave as gs

scene = gs.open_raster("sample-scene.tif")
red = scene["red"]
red_and_nir = scene[["red", "nir"]]

red.dims, red.shape, red_and_nir.gs.variable_names
```

```text
(('y', 'x'), (337, 267), ('red', 'nir'))
```

Use `.isel` for zero-based positions and `.sel` for coordinate labels.
This grid uses metres in EPSG:32610. Find the stored red and near-infrared
values nearest a projected location.

```python
top_left = red.isel(y=0, x=0)
pixel = red_and_nir.sel(x=603_000, y=4_267_000, method="nearest")
values = pixel.compute()
values["red"].item(), values["nir"].item()
```

```text
(3676, 4775)
```

These are [stored integers](metadata.md#declaring-and-decoding-values).
`.compute()` reads the selected data. A time series can also hold
`red(time, y, x)` alongside a static elevation band `dem(y, x)`.
Use `series.isel(time=0)` to select the first observation.

## Stack and split bands

Use `.gs.to_array()` to put compatible bands on a labelled `band` axis.
The order follows your selection. Split that axis back into variables
with `.gs.to_dataset()`.

```python
stacked = red_and_nir.gs.to_array()
restored = stacked.gs.to_dataset()
assert restored.gs.variable_names == ("red", "nir")

stacked.dims, stacked.shape, stacked.band.values.tolist()
```

```text
(('band', 'y', 'x'), (2, 337, 267), ['red', 'nir'])
```

To wrap one two-dimensional band without splitting an axis, use native
`red.to_dataset()`. For an unnamed result such as a spectral index, give
it a name with `ndvi.to_dataset(name="ndvi")` before
[writing a GeoTIFF](../guides/read-write.md#save-selected-bands).
[xarray's data structures](https://docs.xarray.dev/en/stable/user-guide/data-structures.html)
explain these objects in full.

## Objects and accessors

| Data | Object | Accessor |
| --- | --- | --- |
| one band, or bands stacked on `band` | `xr.DataArray` | `.gs` |
| bands on one grid, one variable each | `xr.Dataset` | `.gs` |
| rasters on several grids, such as two satellites | `xr.DataTree` (raster tree) | `.gs` |
| features with geometry | `GeoDataFrame` | `.gs` |
| STAC Items, one per row (a catalog) | `GeoDataFrame` | `.stac` |
| one vector record | `pd.Series` | `.gs` |
| one STAC Item row | `pd.Series` | `.stac` |

See [Accessors](../reference/accessors.md) for the methods on each object.
Use xarray and GeoPandas operations such as indexing, arithmetic, `concat`,
`merge` and `to_crs` directly on these objects.

## Raster trees

A raster tree groups rasters such as imagery and its target or sensors on
different grids. Each raster is a leaf with its own spatial coordinates
and metadata. Grouped storage can preserve this layout.

Download the aligned [training image](../assets/training-image.tif) and
[labels](../assets/training-labels.tif) into your working directory. This
pair covers a different area from the Davis scene.

```python
import xarray as xr

import geosave as gs

image = gs.open_raster("training-image.tif")
target = gs.open_raster("training-labels.tif")
tree = xr.DataTree.from_dict({"image": image, "target": target})
type(image.gs).__name__, type(tree.gs).__name__
```

```text
('GeoDataset', 'GeoDataTree')
```

A [raster pipeline](prediction.md) accepts supplied rasters or acquires
products for a region. It preprocesses the resulting mapping and returns a task-specific
`PipelineOutput`. For example, `SegmentationOutput.class_ids` is a DataArray
and `ClassificationOutput.classifications` is a GeoDataFrame. The output defines how
to [publish its fields](../guides/pipeline.md#publish-the-result).

## Selecting a vector row

A catalog is also a vector. Use `.gs` for its geometry and dates, and
`.stac` for Item conversion and loading. STAC operations check the Item
columns when you call them.

Selecting a single row with `.iloc[i]` drops the table's CRS. A row needs a
field named `geometry`. GeoSave interprets the row's geometry as WGS84
longitude and latitude. **Reproject before selecting a row** because even
projected coordinates can fall inside the valid range of degrees.

```python title="With a catalog in any known CRS"
row = catalog.to_crs("EPSG:4326").iloc[0]

region = row.gs.region
item = row.stac.to_item()
```

For just one Item, `catalog.iloc[[0]].stac.to_items()[0]` keeps the CRS
on a one-row table and converts only that geometry to WGS84.

## Validation

Use the `image` and `tree` from [Raster trees](#raster-trees) below.
Each rule is a function that checks one requirement. Pass the rules your
operation needs to `.gs.validate()`. It runs them in order and stops at the
first failure. The checks leave the data unchanged.

For a Dataset or DataArray, `.gs.validate()` first checks that ODC can
identify a grid and that its [pixel centers](grids.md#keep-pixel-centers-on-the-grid)
agree with the spatial axes. Add `georeferenced` when the operation needs to locate
those pixels on Earth. To stack bands with the same units, packing and
class definitions, also check `same_pixel_meaning`.

```python
from geosave.geodata.raster.rules.common import georeferenced
from geosave.geodata.raster.rules.dataset import same_encoding, same_pixel_meaning

image.gs.validate(georeferenced, same_pixel_meaning, same_encoding)
```

`same_pixel_meaning` checks what the current pixels represent. `same_encoding`
checks whether the bands can share a storage dtype and CF packing. For
example, two decoded reflectance bands can have the same units but different
stored fill codes. `.gs.to_array()` can stack their measurements and leaves
out the conflicting encoding. When publishing a STAC Item, put those bands
in separate COGs to preserve each encoding.

A raster tree first checks that each raster is a leaf with its own grid.
To check that pixels line up across leaves, add `aligned_grids`.

```python
from geosave.geodata.raster.rules.datatree import aligned_grids

tree.gs.validate(aligned_grids)
```

Here `aligned_grids` checks the CRS, resolution and pixel alignment. Cropped
rasters can pass this check even when their extents differ. Use
`same_geobox` from the same module when the extents must also match.
Raster rules inspect metadata without computing pixels. A failed rule raises
`RasterValidationError`. Vector rules check a table or a single row and raise
`VectorValidationError`. Catalog validation checks for STAC Item rows before
applying any additional rules.
