# Blank workspace

The skeleton of a training workspace: a Lightning module, datamodule and
dataset that train a small binary classifier on synthetic features, so the
layout runs before any of it is yours.

```bash
python main.py fit --config configs/train.yaml --trainer.max_epochs 1
```

| File | Holds |
| --- | --- |
| `configs/train.yaml` | the training run: model and data classes, trainer options |
| `training/dataset.py` | one sample `(inputs, target)`; replace with your data |
| `training/datamodule.py` | batching into PyTorch data loaders |
| `training/module.py` | the model, loss and optimizer |

Notebooks go in the workspace root, where they import `training` directly.
