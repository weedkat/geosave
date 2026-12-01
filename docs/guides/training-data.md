# Training data

Turn aligned imagery and labels into model-sized chips that keep their place,
read them as tensors, and merge predictions back onto the grid. Needs the
`ml` extra and the [training image](../assets/training-image.tif) and
[labels](../assets/training-labels.tif), aligned Sentinel-2 and Dynamic World
crops ([source](https://github.com/weedkat/geosave/blob/main/docs/assets/README.md#training-pair)).

## Pair imagery and labels

```python
import xarray as xr

import geosave as gs

image = gs.open_raster("training-image.tif")
labels = gs.open_raster("training-labels.tif")
tree = xr.DataTree.from_dict({"image": image.gs.mask_and_scale(), "labels": labels})
```

A raster tree keeps imagery and labels as separate leaves on one grid, so the
imagery is decoded to reflectance while class IDs stay untouched.

## Cut chips

```python
chips = gs.RasterChipper(tree, size=128, overlap=0.25)
location, chip = next(iter(chips))
pixels = chip.gs.to_tensor()
{name: tuple(tensor.shape) for name, tensor in pixels.items()}
```

```text
{'image': (4, 128, 128), 'labels': (1, 128, 128)}
```

Each chip is a lazy window of the tree; `to_tensor` reads it as one
`(band, y, x)` tensor per leaf. `overlap` shares pixels between neighbours,
and `mode` chooses how the edge is handled (`"shift"`, `"drop"` or padding).

For a model, read chips in batches; each block of chunks is read once:

```python
for batch in chips.iter_batches(4):
    images = batch.to_tensor()["image"]
```

`to_tensor(context={"centroid": "centroid", "day_of_year": "day_of_year"})`
also returns non-pixel inputs some encoders read, from the chip itself.

## Merge predictions back

```python
import numpy as np

merger = gs.RasterMerger(chips, window="hann")
for location, chip in chips:
    scores = np.ones((2, 128, 128), dtype="float32")
    merger.add(location, scores)
(merged,) = merger.merge()
merged.gs.geobox == image.gs.geobox
```

```text
True
```

Each chip's location places its prediction; the window blends overlaps. The
result is a DataArray on the source grid, ready to save or publish.

## Sample time series

```python title="Needs a raster with a time dimension"
for sample in gs.iter_samples(series, "MS", size=3):
    ...
```

`iter_samples` yields windows of consecutive calendar buckets (here, three
months), keeping one observation per bucket and skipping windows with empty
buckets.

## Feed a DataLoader

```python title="Inside a torch Dataset"
from torch.utils.data import DataLoader

loader = DataLoader(dataset, batch_size=8, collate_fn=gs.collate)
```

`gs.collate` batches tensors as PyTorch does and keeps xarray objects as lists,
so a sample can carry its chip for later placement. For crops during
training, `gs.random_crop(tree, 64)` picks one window.
