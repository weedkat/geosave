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
| `data_vars` | spatial variables such as reflectance and nonspatial variables such as cloud percentage per observation |
| `attrs` | metadata about the values, such as their scale factor or nodata |

The [sample scene](../assets/sample-scene.tif) holds four bands on the
same grid. A single name selects a DataArray. A list of names selects
a Dataset, even if the list has just one name.

```python
import geosave as gs

scene = gs.open_raster("sample-scene.tif")
red = scene["red"]
red_and_nir = scene[["red", "nir"]]

red.dims, red.shape, red_and_nir.gs.spatial_vars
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
`.compute()` reads the selected data.

In a time series, `red(time, y, x)` and `dem(y, x)` both span the two
spatial dimensions. Their names appear in `series.gs.spatial_vars`, in
`series.data_vars` order. A variable such as `cloud_cover(time)` does not. Use `series.isel(time=0)` for the first observation.

| Operation | What happens to the other variables |
| --- | --- |
| Decode the bands | `cloud_cover(time)` and other nonspatial variables stay unchanged. |
| Plot, or compute raster or zonal statistics | Only spatial variables contribute bands. |
| Crop | xarray slices every variable that uses a cropped axis. |
| Reproject | Independent variables pass through. Drop fields tied to the old grid, such as `scan_angle(x)`, before changing grids. xarray raises an error if the old and new axis lengths conflict. |
| Composite over time | Only dated bands are reduced. Static variables such as `dem(y, x)` stay in the result. Per-observation properties drop out because the new dates describe intervals. |

## Stack and split bands

Use xarray's `.to_dataarray("band")` to put the bands on a labelled `band`
axis for computation. xarray stacks every data variable, so select the bands
first, in the order you need.

| Output | What travels with the pixels |
| --- | --- |
| `.to_dataarray("band")` | Grid, band labels and coordinates such as `time` |
| `.to_dataarray("band").gs.to_tensor()` | Grid and dates |

Stacking gives every band one dtype and drops the metadata of each band, such
as its units, nodata and class names. [Decode](metadata.md#declaring-and-decoding-values)
the bands before stacking, and keep the Dataset when you want to save them.

Split the axis back into variables with `.to_dataset("band")`.

```python
stacked = red_and_nir.to_dataarray("band")
restored = stacked.to_dataset("band")
assert restored.gs.spatial_vars == ("red", "nir")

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
| bands on one grid and any nonspatial variables | `xr.Dataset` | `.gs` |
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
('GSDatasetAccessor', 'GSDataTreeAccessor')
```

A [raster pipeline](prediction.md) accepts supplied rasters or acquires
products for a region. It preprocesses the resulting mapping and returns a task-specific
`PipelineOutput`. For example, `SegmentationOutput.class_ids` is a DataArray
and `ClassificationOutput.classifications` is a GeoDataFrame. See how to
[save each result](../guides/pipeline.md#publish-the-result).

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

## Checks

Each operation checks what it needs and raises an error that names the problem.

| Check | Error |
| --- | --- |
| `.gs.geobox` on values without a pixel grid | `RasterValidationError` |
| rasters on different grids | `xarray.AlignmentError` |
| a class ID or nodata code outside the pixel dtype | `OverflowError` |
| composites of packed values, or averages of class IDs | `RasterValidationError` |
| `.gs.to_cog()` and `.gs.to_geotiff()` on bands with different dtypes, class names or packing | `RasterValidationError` |

On a GeoDataFrame or row, `.gs.validate()` checks that each geometry is
present, nonempty and valid. Passing vector rules runs only the requested
checks. For example, `valid_timespan` checks dates and interval bounds when
supplied and accepts undated rows. Vector rules raise `VectorValidationError`.
Catalog validation always checks the required STAC Item columns. An Item
can have a null geometry.
