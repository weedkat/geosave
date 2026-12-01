# Supervised semantic segmentation

Train on aligned image and class-mask chips. The starter expects single-observation
GeoTIFF images with bands B02, B03, B04 and B08 in Sentinel-2 reflectance units
or CF-packed reflectance. Each label file has one integer band of source label
codes on exactly the same grid. The dataset's `remap` lists every code with its
class ID, or with `ignore_index` for a code that is not trained; codes may share
a class ID. Pixels at the label's declared nodata are ignored. The example has
two classes and uses 255 for ignored pixels.

## Train

1. Set the paired image and label paths in `configs/supervised.yaml`.
2. Adjust the model, number of classes, `remap`, ignore index and optimizer there.
3. Run:

```bash
python main.py fit --config configs/supervised.yaml
```

The default DINOv3 encoder downloads pretrained weights; for an offline CPU
run choose the `small_cnn` encoder and `unet` decoder. Training saves
`last.ckpt` under `artifacts/<model_name>/version_N/checkpoints/`; continue a
run with its resolved config and `--ckpt_path PATH`.

Validation and test read whole tiles (`RasterTileDataset`): the module cuts
each tile into chips (`chip_size`, `overlap`, `mode`), runs the model, merges
the logits back onto the tile (`window`) and scores them against the tile's
labels, as the pipeline predicts a region. Keep these settings in step with
`configs/pipeline.yaml`.
`python scripts/prepare_example.py` shows decoding one packed image.

## Where the code lives

| File | Holds |
| --- | --- |
| `configs/*.yaml` | the training run: model chain, data, optimizer, callbacks |
| `processing/preprocessing.py` | the `Reflectance` step, shared by training and prediction |
| `training/` | the Lightning module, datamodule and dataset, when created with `--copy-training`; edit them freely |

Without `training/`, the config selects the classes of `geosave.ml.torch.tasks.segmentation.supervised` from the
library, and they update with geosave. Subclass one in the workspace and point
its `class_path` at your class to change it. With `training/`, `datasets.py`
imports its sample types from `training` when it defines them.

## Predict and release

`configs/pipeline.yaml` turns a region into a published map with the trained
model: Sentinel-2 ingestion, the `Reflectance` step, the predictor and COG
publishing. Set the predictor's settings there.

```python
import geosave as gs
from geosave.ml import Pipeline
from geosave.ml.torch.tasks.segmentation.supervised import Module

checkpoint = "artifacts/<model_name>/version_0/checkpoints/last.ckpt"
module = Module.load_from_checkpoint(checkpoint, weights_only=False)  # your own checkpoint
pipeline = Pipeline.from_config("configs/pipeline.yaml", module.model)

region = gs.GeoRegion.from_bbox((-121.82, 38.52, -121.79, 38.55), timespan="2025-06")
class_map = pipeline(pipeline.ingest(region))
pipeline.publisher(class_map, "output/2025-06")

pipeline.push_to_hub("your-account/your-model")  # model and pipeline, loaded back with Pipeline.from_pretrained
```

With `--copy-training`, import `Module` from `training` instead.
