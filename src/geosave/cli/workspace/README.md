# GeoSave workspace

Use this workspace to train a built-in method or develop your own method
or model. Install [GeoSave with the `ml` extra](https://weedkat.github.io/geosave/get-started/install/)
and run commands from this directory. The `configs/` folder starts empty.
Each experiment's YAML selects the training classes by `class_path`.

## Train a built-in method

Start with supervised segmentation. If you also have unlabelled training
imagery, [train with FixMatch](https://weedkat.github.io/geosave/guides/train/#train-with-fixmatch)
using a second table of image paths.
For continuous measurements such as canopy height, follow
[Train a regression model](https://weedkat.github.io/geosave/guides/train/#train-a-regression-model).
For a single class per area, follow
[Train an image classifier](https://weedkat.github.io/geosave/guides/train/#train-an-image-classifier).
With unlabelled imagery alone, [pretrain an encoder](https://weedkat.github.io/geosave/guides/train/#pretrain-an-encoder)
and transfer its weights to a downstream task.

### Supervised segmentation

1. Pair each image with one integer target band on the same grid. Follow
   [Training data](https://weedkat.github.io/geosave/guides/training-data/)
   to build `data/table.csv` or a Parquet table. Each row gives the `image`
   and `target` paths relative to the table and a `split` of `train`, `val`
   or `test`.
2. Copy the [Train config](https://weedkat.github.io/geosave/guides/train/#the-config)
   into `configs/supervised.yaml`. Match the table path, bands, class IDs and
   nodata to your files. The example uses four Sentinel-2 bands, two classes
   and nodata 255.
3. Check the config, fit the model and test your run's checkpoint.

```bash
python main.py fit --config configs/supervised.yaml --print_config
python main.py fit --config configs/supervised.yaml
python main.py test --config configs/supervised.yaml \
    --ckpt_path artifacts/segmentation-supervised/version_0/checkpoints/last.ckpt
```

The example logger writes checkpoints and logs under
`artifacts/segmentation-supervised/version_N/`. Adjust `version_0` to your run.
Follow [Predict and release](https://weedkat.github.io/geosave/guides/train/#predict-and-release)
to save the trained model together with its pipeline. The example release
can fetch imagery for a region or reuse your own rasters.

## Recommended structure

```text
.
├── main.py              launcher: python main.py fit | validate | test --config ...
├── configs/             one YAML per experiment
├── data/                imagery and tables (not committed)
│   ├── table.csv        one temporal sample and target per row
│   ├── train/           training imagery and targets
│   ├── val/             validation pairs
│   └── test/            held-out pairs
├── artifacts/           runs: checkpoints and logs per logger name (not committed)
├── eda.ipynb            exploration, table building and result figures
├── scripts/             long jobs only, such as ingestion
├── modules/             your own encoder, decoder or head (nn.Module)
│   └── __init__.py
└── training/            your own Lightning module, datamodule and dataset
    ├── __init__.py
    ├── module.py
    ├── datamodule.py
    └── dataset.py
```

`main.py`, `configs/`, `data/` and `artifacts/` are created for you. Add the
rest when you need it.

## Develop your own code

The workspace root is importable from `main.py` and from notebooks at the
root. To select your own training class, change the corresponding
`class_path` in the experiment config.

```yaml
# Your subclass of a library task module
model:
  class_path: training.module.LandcoverModule
```

Put your model components in `modules/` and your Lightning classes and
datasets in `training/`. Follow [Develop](https://weedkat.github.io/geosave/guides/develop/)
for the training and model interfaces. Custom classes used by the released
model or its stages must be importable wherever the release runs.

## Environment

`.env.example` sets GDAL's block cache small, as DataLoader workers each
hold their own, and lists credentials and GDAL options for reading imagery
from the Copernicus Data Space Ecosystem. Copy the settings you need to
`.env`. The launcher loads it before each run.
