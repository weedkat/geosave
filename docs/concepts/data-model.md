# Data model

GeoSave works on the objects the ecosystem already uses, and adds methods to
them through accessors.

| Data | Object | Accessor |
| --- | --- | --- |
| one band, or bands stacked on `band` | `xr.DataArray` | `.gs` |
| bands on one grid, one variable each | `xr.Dataset` | `.gs` |
| rasters on several grids, such as two satellites | `xr.DataTree` (raster tree) | `.gs` |
| features with geometry | `GeoDataFrame` | `.gs` |
| STAC Items, one per row (a catalog) | `GeoDataFrame` | `.stac` |

```python
import xarray as xr

import geosave as gs

image = gs.open_raster("training-image.tif")
labels = gs.open_raster("training-labels.tif")
tree = xr.DataTree.from_dict({"image": image, "labels": labels})
type(image.gs).__name__, type(tree.gs).__name__
```

```text
('GeoDataset', 'GeoDataTree')
```

Everything xarray and GeoPandas do still works: indexing, arithmetic,
`concat`, `merge`, `to_crs`. GeoSave never returns a wrapper; a method on
`.gs` returns another native object.

## Raster trees

A raster tree holds rasters that cannot share one Dataset: different grids,
different dtypes, imagery beside labels. Each raster is a leaf; leaves keep
their own coordinates and metadata. The [pipeline](../guides/pipeline.md)
passes one leaf per collection; [chips](../guides/training-data.md) cut every
leaf with the same window.

## Validation

`validate` checks that an object has the structure an operation needs, and
raises with the fix when it does not:

```python
from geosave.geodata.core.raster.rules.datatree import same_grid

tree.gs.validate(same_grid)
```

A rule only reads metadata; it never computes pixels or changes the object.
Operations run the rules they need themselves; call `validate` to check data
early.
