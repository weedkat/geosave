# Lazy execution

By default `gs.open_raster` loads metadata and builds a Dask array for each
band. Pixel operations can wait until you need the values. With the
[sample scene](../assets/sample-scene.tif), split each axis into chunks
of up to 128 pixels and inspect the sizes before computing anything.

```python
import geosave as gs

scene = gs.open_raster("sample-scene.tif", chunks={"y": 128, "x": 128})
ndvi = gs.features.ndvi(scene, nir="nir", red="red")
ndvi.chunks
```

```text
((128, 128, 81), (128, 128, 11))
```

The three row chunks and three column chunks make nine blocks. Select a
64 × 64 window in the first block, then request just its mean.

```python
window = ndvi.isel(y=slice(0, 64), x=slice(0, 64))
mean = window.mean().compute()
round(mean.item(), 4)
```

```text
0.3365
```

`.compute()` returns the result in memory. The original `ndvi` stays
lazy. `.load()` loads the object you call it on in place.

| Reads pixels | Stays lazy |
| --- | --- |
| rendering a plot or map, `.compute()`, `.load()` | selecting bands or areas, crop |
| `.to_numpy()`, `.gs.to_tensor()`, `gs.raster_stats` | `mask_and_scale`, indices, masks |
| writing a file (unless `compute=False`) | reproject, composite |

A small window can still read a whole file block or chunk. For model inputs,
compute a batch of chips together so chips that share a chunk read it once.
[Merging a large prediction](../guides/training-data.md#merge-predictions-back)
holds the accumulators in memory unless the merger is given a `store`.
