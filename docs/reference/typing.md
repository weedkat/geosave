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
for preprocessing and sampling. A type checker may infer `Any` for
`.gs` on a value selected from a `NamedRasters` mapping.

::: geosave.typing
    options:
      show_root_heading: false
      show_submodules: false
