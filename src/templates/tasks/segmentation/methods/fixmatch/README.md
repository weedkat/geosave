# FixMatch semantic segmentation

Combine labelled image/mask chips with unlabelled imagery. Weakly augmented
unlabelled pixels give confident pseudo-labels to the same pixels strongly augmented.

## Train

1. Point `RasterDataset` in `configs/fixmatch.yaml` at aligned image and label
   GeoTIFFs. The default expects Sentinel-2 B02, B03, B04 and B08, two classes
   and ignore index 255.
2. Write `datasets.py` with a `MyUnlabeledDataset` for your imagery, returning
   `inputs` with named, prepared tensors in the labelled bands' order and units.
   Only photometric transforms belong in the strong view.
3. Run:

```bash
python main.py fit --config configs/fixmatch.yaml
```

Validation and test read whole tiles (`RasterTileDataset`): the module cuts
each tile into chips (`chip_size`, `overlap`, `mode`), runs the model, merges
the logits back onto the tile (`window`) and scores them against the tile's
labels, as the pipeline predicts a region. Keep these settings in step with
`configs/pipeline.yaml`.

## Where the code lives

| File | Holds |
| --- | --- |
| `configs/*.yaml` | the training run: model chain, data, optimizer, callbacks |
| `processing/preprocessing.py` | the `Reflectance` step, shared by training and prediction |
| `training/` | the Lightning module, datamodule and dataset, when created with `--copy-training`; edit them freely |

Without `training/`, the config selects the classes of `geosave.ml.torch.tasks.segmentation.fixmatch` from the
library, and they update with geosave. Subclass one in the workspace and point
its `class_path` at your class to change it. With `training/`, `datasets.py`
imports its sample types from `training` when it defines them.

FixMatch extends supervised segmentation; with `--copy-training` it still
imports its labelled dataset from the library.

## Predict and release

`configs/pipeline.yaml` turns a region into a published map with the trained
model: Sentinel-2 ingestion, the `Reflectance` step, the predictor and COG
publishing. Set the predictor's settings there.

```python
import geosave as gs
from geosave.ml import Pipeline
from geosave.ml.torch.tasks.segmentation.fixmatch import Module

checkpoint = "artifacts/<model_name>/version_0/checkpoints/last.ckpt"
module = Module.load_from_checkpoint(checkpoint, weights_only=False)  # your own checkpoint
pipeline = Pipeline.from_config("configs/pipeline.yaml", module.model)

region = gs.GeoRegion.from_bbox((-121.82, 38.52, -121.79, 38.55), timespan="2025-06")
class_map = pipeline(pipeline.ingest(region))
pipeline.publisher(class_map, "output/2025-06")

pipeline.push_to_hub("your-account/your-model")  # model and pipeline, loaded back with Pipeline.from_pretrained
```

With `--copy-training`, import `Module` from `training` instead.
