# Training data

With your own files, [build the table](#build-the-table) and
[check a pair](#check-a-pair) before fitting a model. To follow one
sample from a raster to tensors and back, [work with chips directly](#work-with-chips-directly)
using the two small files from [Train](train.md#train-on-the-sample-pair).

## Prepare a supervised segmentation project

The [Train guide](train.md) uses `SemSegDataModule`. Each row of the CSV
or Parquet table pairs **one temporal sample with one target**. A sample
can include several sensors and several observations. Keep whole rasters
on disk. The Dataset cuts each pair into spatial chips for its split.

| Column | Meaning in this example |
| --- | --- |
| `image` | Sentinel-2 L2A raster with bands `B02`, `B03`, `B04`, `B08` and their scale, offset and fill metadata. |
| `target` | One two-dimensional integer band on the image grid. Use 0 for background, 1 for the target class and 255 for unlabelled pixels. |
| `split` | Use `train` to fit, `val` to evaluate during fitting and `test` for held-out evaluation. |

Choose the splits before chipping. Keep overlapping coverage from the same
area in one split to avoid scoring the model on pixels it trained on. The
table determines membership. Separate directories are a convenient way to
organize the files.

```text
data/
├── train/
│   ├── scene_a.tif
│   ├── scene_a_target.tif
│   ├── scene_b.tif
│   └── scene_b_target.tif
├── val/
│   ├── scene_c.tif
│   └── scene_c_target.tif
└── test/
    ├── scene_d.tif
    └── scene_d_target.tif
```

### Build the table

From the [workspace root](train.md#create-a-workspace), pair each
`*_target.tif` with its image. For example, `scene_a_target.tif` matches
`scene_a.tif` in the same folder. The script writes `data/table.csv`.
Adapt the file pattern and suffix to your naming scheme.

```python title="In the workspace, with your image and target files"
from pathlib import Path

import pandas as pd

folder = Path("data")
rows = []

for split in ("train", "val", "test"):
    for target in sorted((folder / split).glob("*_target.tif")):
        image = target.with_name(target.name.removesuffix("_target.tif") + ".tif")
        if not image.is_file():
            raise FileNotFoundError(image)

        rows.append({
            "image": image.relative_to(folder).as_posix(),
            "target": target.relative_to(folder).as_posix(),
            "split": split,
        })

if not rows:
    raise FileNotFoundError("No *_target.tif files in data/train, data/val or data/test")

table = pd.DataFrame(rows)
print(table["split"].value_counts())

table.to_csv(folder / "table.csv", index=False)
```

The layout above gives two training rows, one validation row and one test
row. Check these counts against your files. An image without a matching
target stays out of this table. You can use unlabelled training imagery
in a separate [FixMatch table](train.md#train-with-fixmatch) or
[pretrain an encoder](train.md#pretrain-an-encoder) entirely on unlabelled imagery.

For Parquet, use `table.to_parquet(folder / "table.parquet", index=False)`
and set `data.init_args.table` to `data/table.parquet`. With other column
names, set `raster_columns`, `target_column` and `split_column` in the same section.
Give each additional source raster its own column and include its name in
`raster_columns`. For example, a Sentinel-2 cloud mask can read `SCL` from the
image or from a second raster on its grid. The Dataset reserves the name
`target` for the labels, so choose another name for each model pixel input.

### Pair a time series with a target

Choose imagery for which the target is valid. A target can carry a scalar
date, and the imagery can have different acquisition times. The row
establishes the pairing. GeoSave does not match the files by timestamp.

After preprocessing, the sampling settings must produce exactly one
temporal sample per row in every split. For example, with
`sampling: {freq: MS, size: 3}` and the default stride, January through
March form one three-frame sample. Adding April produces a second sample
covering February through April. To train on both, prepare a separate row
with the corresponding imagery and target for each period.

Dataset construction raises an error if the row yields zero or multiple
samples, even if `missing: skip` removed every candidate. A released
pipeline can still [predict multiple samples](pipeline.md#data-shapes-and-ownership)
in one run.

### Check a pair

The model inputs and target for one row must share a CRS, transform and
shape after preprocessing. Different rows may have different grids and
sizes. Check one pair before starting the run.

```python title="From the workspace root with data/table.csv"
from pathlib import Path

import geosave as gs

folder = Path("data")
row = gs.open_table(folder / "table.csv").iloc[0]
image = gs.open_raster(folder / row["image"])
target = gs.open_raster(folder / row["target"])

assert image.gs.geobox is not None
assert image.gs.geobox == target.gs.geobox
assert {"B02", "B03", "B04", "B08"}.issubset(image.data_vars)

(labels,) = target.data_vars.values()
assert labels.ndim == 2 and labels.dtype.kind in "iu"
print(labels.gs.nodata, labels.isin([0, 1, 255]).all().compute().item())
```

The last line reads this target's pixels. Expect `255 True` when the file
declares 255 as nodata and contains only the example codes. Without a
remap, the Dataset passes the class IDs through. Check their range before
training. To convert other codes, set `remap` in the
[training config](train.md#match-the-config-to-your-files). Map every
observed code to a class ID or nodata.

## Work with chips directly

This independent example is for [developing a method](develop.md) or
examining the sampling operations. It uses the `ml` extra and two small
downloads, a [training image](../assets/training-image.tif) and
[target](../assets/training-labels.tif). The
[teaching pair](https://github.com/weedkat/geosave/blob/main/docs/assets/README.md#training-pair)
uses band names `red`, `green`, `blue`, `nir` and a ten-class legend. The
two-class Sentinel-2 config above expects different band names and labels.

### Pair imagery and its target

```python
import xarray as xr

import geosave as gs

image = gs.open_raster("training-image.tif")
target = gs.open_raster("training-labels.tif")

tree = xr.DataTree.from_dict({"image": image.gs.mask_and_scale(), "target": target})
```

A raster tree keeps imagery and target as separate leaves on one grid, so the
imagery is decoded to reflectance while class IDs stay untouched.

### Cut chips

```python
chips = gs.RasterChipper(tree, size=128, overlap=0.25)
chip = chips[0]

pixels = chip.gs.to_tensor()
{name: tuple(tensor.shape) for name, tensor in pixels.items()}
```

```text
{'image': (4, 128, 128), 'target': (1, 128, 128)}
```

Each chip is a lazy window of the tree. `to_tensor` reads it as one
`(band, y, x)` tensor per leaf. Here the chips overlap by 32 pixels
(`0.25 × 128`). The chipper advances 96 pixels at a time and
reflects the edge where the last chip extends past the image.

```text
Along each axis         start    end (exclusive)
First chip                  0    128
Second chip                96    224
Third chip                192    320   (64 pixels of padding)

3 rows × 3 columns = 9 chips
```

`chips[i]` is the chip at chip index `i`, and `chips.locations[i]` where it
sits. Compute a batch of chips together so chips that share a chunk read it
once.

```python
from dask import compute

batch = compute(*[chips[chip_index] for chip_index in range(4)])
images = [chip.gs.to_tensor()["image"] for chip in batch]
```

`to_tensor(context={"centroid": read_centroid, "day_of_year": read_day_of_year})`
also returns non-pixel inputs some encoders read from the chip itself. The
readers live in `geosave.geodata.raster.context.spatial` and `.temporal`.
If a model uses the grid's EPSG code, `read_epsg_code` returns it as a
scalar integer. Annotate the model input with `EPSGCode[torch.Tensor]`
to select this reader by type.

### Merge predictions back

Check the merge with a known result. Calculate NDVI on each chip and
compare the merged pixels with NDVI calculated on the original image.
The merger needs `(band, y, x)`, so add a leading axis to the 2D index.

```python
import numpy as np

merger = gs.RasterMerger(chips, window="hann")

for chip_index in range(len(chips)):
    chip_image = chips[chip_index]["image"].gs.to_dataset()
    chip_ndvi = gs.features.ndvi(chip_image, nir="nir", red="red")
    source_index = merger.add(chip_index, chip_ndvi.values[None])

    if source_index is not None:
        merged = merger.merge(source_index)

merger.check_complete()
ndvi = gs.features.ndvi(image, nir="nir", red="red")
np.testing.assert_allclose(merged[0], ndvi.values, atol=1e-6)
print(merged.shape)
```

```text
(1, 256, 256)
```

`add` returns the source index once a raster's last chip arrives.
`merge` discards padding and blends overlaps on
`chips.sources[source_index].geobox`. For segmentation, pass the model's
per-class chip logits in place of the one NDVI band. Choose the winning
class after merging, as the [predictor](pipeline.md#data-shapes-and-ownership) does.

### Sample time series

`iter_samples` groups consecutive calendar buckets into temporal samples.
Here each sample covers three months, with one observation per month. By
default, a sample is skipped if any dated raster lacks an observation in
any bucket. A single-bucket sample has a scalar `time` coordinate, so the
model reads it as one image. For a multi-frame model, set
`sampling: {freq: MS, size: 3}` under `data.init_args`
to request three monthly frames. A raster without a `time` dimension needs
no `sampling` setting.

`gs.stack_samples` collects one result per sample into a Dataset on `time`.
For example, take the last observation in each month and average NDVI over
three consecutive months. Each date labels the start of a sample, and
`start_datetime` and `end_datetime` record the period the observations cover.

```python title="Needs a dated Sentinel-2 series with three consecutive months"
ndvi = gs.features.ndvi(series, nir="B08", red="B04")

results = []
timespans = []
for sample in gs.iter_samples(ndvi, "MS", size=3):
    results.append(sample.mean("time").to_dataset(name="ndvi"))
    timespans.append(sample.gs.timespan)

averages = gs.stack_samples(results, timespans)
```

All results must share one grid and the same spatial dimension names.
The [pipeline predictor](pipeline.md#data-shapes-and-ownership) does this
automatically after merging each sample's chips.

### Feed a DataLoader

Use the chipper above as a Dataset when you want a batch of lazy windows.

```python
from torch.utils.data import DataLoader

loader = DataLoader(chips, batch_size=4, collate_fn=list)
chip_batch = next(iter(loader))
assert len(chip_batch) == 4
assert chip_batch[0].gs.geobox == chips[0].gs.geobox
```

`collate_fn=list` keeps each lazy chip on its own grid. GeoSave's built-in
training and prediction datasets return tensors and chip indexes, so they
use PyTorch's default batching. For crops during training,
`gs.random_crop(tree, 64)` picks one window.
