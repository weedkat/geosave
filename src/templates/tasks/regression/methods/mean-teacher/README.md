# Mean Teacher dense regression

Train on labelled pixel values and unlabelled imagery. The student learns from
known targets and matches the moving-average teacher on unlabelled images.

## Train

1. Write `datasets.py` with a labelled `MyDataset` returning the regression
   `Sample`, and a `MyUnlabeledDataset` returning its `InputSample`.
2. Set the variable names and data selection in `configs/mean-teacher.yaml`.
3. Run:

```bash
python main.py fit --config configs/mean-teacher.yaml
```

## Where the code lives

| File | Holds |
| --- | --- |
| `configs/*.yaml` | the training run: model chain, data, optimizer, callbacks |
| `processing/preprocessing.py` | the `Reflectance` step, shared by training and prediction |
| `training/` | the Lightning module, datamodule and dataset, when created with `--copy-training`; edit them freely |

Without `training/`, the config selects the classes of `geosave.ml.torch.tasks.regression.mean_teacher` from the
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
from geosave.ml.torch.tasks.regression.mean_teacher import Module

checkpoint = "artifacts/<model_name>/version_0/checkpoints/last.ckpt"
module = Module.load_from_checkpoint(checkpoint, weights_only=False)  # your own checkpoint
pipeline = Pipeline.from_config("configs/pipeline.yaml", module.model)

region = gs.GeoRegion.from_bbox((-121.82, 38.52, -121.79, 38.55), timespan="2025-06")
quantities = pipeline(pipeline.ingest(region))
pipeline.publisher(quantities, "output/2025-06")

pipeline.push_to_hub("your-account/your-model")  # model and pipeline, loaded back with Pipeline.from_pretrained
```

With `--copy-training`, import `Module` from `training` instead. `module.model` is
the student; `module.teacher`, its moving average, is often the better model to release.
