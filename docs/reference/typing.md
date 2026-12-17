# geosave.typing

Use `Dataset`, `DataArray`, `DataTree` or `GeoDataFrame` in annotations
when you know the object a function works on. These names refer to the
native classes at runtime and describe GeoSave's accessors to type checkers.

```python
from geosave.typing import Dataset


def variable_count(image: Dataset) -> int:
    return len(image.gs.variable_names)
```

`Raster`, `NamedRasters` and `RasterLike` accept native xarray inputs
for preprocessing and temporal grouping. A type checker may infer `Any` for
`.gs` on a value selected from a `NamedRasters` mapping.

GeoSave openers and built-in products provide accessor hints automatically.
For an existing xarray or GeoPandas object, [`gs.typed`](geosave.md#geosave.typed)
enables editor completion and hover documentation. It returns the same object
without copying or reading data.

```python
import xarray as xr

import geosave as gs

scene = xr.Dataset({"red": (("y", "x"), [[1, 2], [3, 4]])})
scene = gs.typed(scene)
print(scene["red"].gs.nodata)
```

The editor infers `.gs` on a Dataset, DataArray, DataTree or GeoDataFrame.
GeoDataFrames also get `.stac` hints. Catalog methods still require STAC Item
columns.

Use `ChippingOptions` and `TemporalOptions` from `geosave.typing` to annotate
keyword dictionaries for `gs.RasterChipper` and `gs.iter_temporal`.

::: geosave.typing
    options:
      show_root_heading: false
      show_submodules: false
