# Masked image modelling

Learn to reconstruct masked patches of the image input. Each sample holds
named tensors under `inputs`; the module makes the reconstruction target.

## Train

1. Write `datasets.py` with a `MyDataset` returning the `Sample` of the
   pretraining task.
2. Set the reconstruction input, patch size and mask ratio in `configs/mim.yaml`.
3. Run:

```bash
python main.py fit --config configs/mim.yaml
```

Training and validation score the hidden patches. Use the trained encoder as
the starting point of another task's model chain.

## Where the code lives

| File | Holds |
| --- | --- |
| `configs/*.yaml` | the training run: model chain, data, optimizer, callbacks |
| `processing/preprocessing.py` | the `Reflectance` step, shared by training and prediction |
| `training/` | the Lightning module, datamodule and dataset, when created with `--copy-training`; edit them freely |

Without `training/`, the config selects the classes of `geosave.ml.torch.tasks.pretraining.mim` from the
library, and they update with geosave. Subclass one in the workspace and point
its `class_path` at your class to change it. With `training/`, `datasets.py`
imports its sample types from `training` when it defines them.
