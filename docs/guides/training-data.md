# Training data

With your own files, [build the table](#build-the-table) and
[check a pair](#check-a-pair) before fitting a model.

## Prepare raster pairs

| Target | Example | Method |
| --- | --- | --- |
| Integer class IDs | Land cover | [Supervised segmentation](../reference/tasks.md#segmentationsupervised) |
| Class IDs plus a separate table of images without targets | Land cover with extra imagery | [FixMatch](../reference/tasks.md#segmentationfixmatch) |
| Named measurements | Height in metres | [Regression](../reference/tasks.md#regressionsupervised) |

Each labelled row pairs one prepared image or series with a target.
Keep whole rasters on disk. The following example uses the
[supervised workspace](train.md#create-a-workspace).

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
in a separate [FixMatch table](../reference/tasks.md#segmentationfixmatch).

For Parquet, use `table.to_parquet(folder / "table.parquet", index=False)`
and set `data.init_args.table` to `data/table.parquet`. With other column
names, set `raster_columns`, `target_column` and `split_column` in the same section.
Give each additional source raster its own column and include its name in
`raster_columns`. For example, a Sentinel-2 cloud mask can read `SCL` from the
image or from a second raster on its grid. The Dataset keeps labels separate
from named model inputs.

### Pair a time series with a target

Choose imagery for which the target is valid. A target can carry a scalar
date, and the imagery can have different acquisition times. The row
establishes the pairing. GeoSave does not match the files by timestamp.

The Dataset preserves the time dimensions produced by preprocessing. For
a three-frame model, put January through March in one row and February
through April in another, each paired with the corresponding target.
For a single-image model, prepare a single image with a scalar date.
A length-one time dimension still adds an axis to the model input.

The released pipeline uses the `temporal_*` settings to
[predict multiple groups](../reference/ml.md#task-outputs) in one run.
Prepare each training and evaluation row to match one such prediction window.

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

The last line reads the target array. Expect `255 True` when the file
declares 255 as nodata and contains only the example codes. Without a
remap, the Dataset passes the class IDs through. Check their range before
training. To convert other codes, set `remap` in the
[training config](train.md#match-the-config-to-your-files). Map every
observed code to a class ID or nodata.
