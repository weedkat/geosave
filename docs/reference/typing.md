# geosave.typing

Use `Dataset`, `DataArray`, `DataTree` or `GeoDataFrame` in annotations
when you know the object a function works on. These names refer to the
native classes at runtime and describe GeoSave's accessors to type checkers.

```python
from geosave.typing import Dataset


def band_count(image: Dataset) -> int:
    return len(image.gs.spatial_vars)
```

`Raster`, `NamedRasters` and `RasterLike` accept native xarray inputs
for preprocessing and temporal grouping. A type checker may infer `Any` for
`.gs` on a value selected from a `NamedRasters` mapping.

`SomeTimespan` describes the date or interval accepted by a region request.
A partial date such as `"2024-02"` covers the full month. `Freq` describes
the pandas offset alias used to group observations, such as `"MS"` for
monthly groups starting on the first of each month.

GeoSave openers and built-in products provide accessor hints automatically.
For an existing xarray or GeoPandas object, [`gs.typed`](geosave.md#geosave.typed)
enables editor completion and hover documentation. It returns the same object
without copying or reading data.

```python
import xarray as xr

import geosave as gs

scene = xr.Dataset({"red": (("y", "x"), [[1, 2], [3, 4]])})
scene = gs.typed(scene)
print(band_count(scene))
```

The editor infers `.gs` on a Dataset, DataArray, DataTree or GeoDataFrame.
GeoDataFrames also get `.stac` hints. Catalog methods still require STAC Item
columns.

::: geosave.typing
    options:
      show_root_heading: false
      show_submodules: false
