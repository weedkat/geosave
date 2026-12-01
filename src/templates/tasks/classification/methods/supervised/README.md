# Supervised chip classification

Predict one class per image chip. Each sample holds prepared tensors under
`inputs` and a scalar integer `target`.

## Train

1. Write `datasets.py` with a `MyDataset` returning the `Sample` of the
   classification task.
2. Set the class count and data selection in `configs/supervised.yaml`.
3. Run:

```bash
python main.py fit --config configs/supervised.yaml
```

## Where the code lives

| File | Holds |
| --- | --- |
| `configs/*.yaml` | the training run: model chain, data, optimizer, callbacks |
| `processing/preprocessing.py` | the `Reflectance` step, shared by training and prediction |
| `training/` | the Lightning module, datamodule and dataset, when created with `--copy-training`; edit them freely |

Without `training/`, the config selects the classes of `geosave.ml.torch.tasks.classification.supervised` from the
library, and they update with geosave. Subclass one in the workspace and point
its `class_path` at your class to change it. With `training/`, `datasets.py`
imports its sample types from `training` when it defines them.

Region prediction for chip classification has no library predictor yet.
