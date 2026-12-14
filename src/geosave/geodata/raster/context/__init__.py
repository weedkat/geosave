"""Context: non-pixel model inputs read from a raster beside its pixels.

```text
typing.py     the context types, generic over the array: Centroid[np.ndarray], Centroid[torch.Tensor]
spatial.py    readers of the grid: transform, epsg_code, centroid
temporal.py   readers of the dates: time, year, day_of_year, week, hour
readers.py    CONTEXT_READERS, each context type's reader; read_context
```
"""
