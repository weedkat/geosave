# Lazy execution

A lazy raster describes pixel work to run later. Opening, selecting, cropping,
decoding and computing indices build that work without reading pixels.

```python
import geosave as gs

scene = gs.open_raster("sample-scene.tif", chunks={"y": 128, "x": 128})
ndvi = gs.features.ndvi(scene, nir="nir", red="red")
ndvi.chunks
```

```text
((128, 128, 81), (128, 128, 11))
```

| Reads pixels | Stays lazy |
| --- | --- |
| plot, explore, `.compute()`, `.load()` | selecting bands or areas, crop |
| `to_numpy`, `to_tensor` | `mask_and_scale`, indices, masks |
| writing a file (unless `compute=False`) | reproject, composite |

Select first, then compute. A small window can still read a whole file block
or chunk, and lazy inputs do not bound the memory an output needs: merging a
large prediction holds its accumulators unless the merger is given a `store`.
For model inputs, `RasterChipper.iter_batches` reads one block of chunks at a
time.
