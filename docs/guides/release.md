# Release

Save a model chain, or a whole pipeline, to a folder or the Hugging Face Hub,
and load it back by name. Needs the `ml` extra.

## Save and load a model

```python
from pathlib import Path

from geosave.ml.torch import ModelChain

model = ModelChain.from_config({
    "encoder": {"name": "small_cnn", "init_args": {"in_channels": 2, "input_size": 64}},
    "decoder": {"name": "unet"},
    "head": {"name": "segmentation", "init_args": {"num_classes": 3}},
})
model.save_pretrained("release")
reloaded = ModelChain.from_pretrained("release")
sorted(path.name for path in Path("release").iterdir())
```

```text
['README.md', 'config.json', 'model.safetensors']
```

A release holds the chain's config, its weights as safetensors and a model
card. It loads without fetching the encoders' upstream weights again. A chain
must be built with `from_config` to be released.

## Push to the Hub

```python title="Needs a Hugging Face token with write access"
commit = model.push_to_hub("your-account/landcover-model")
model = ModelChain.from_pretrained("your-account/landcover-model", revision=commit.oid)
```

Pin a commit or a tag for deployment. Keep one model per repository and
release new versions as tags.

## Release a pipeline

```python title="Needs a pipeline and a token"
pipeline.push_to_hub("your-account/landcover-s2")
pipeline = Pipeline.from_pretrained("your-account/landcover-s2")
```

The repository holds `pipeline.yaml` with every stage's configuration and the
model's own release, so one name brings back the whole [pipeline](pipeline.md).
Stage classes must be importable where the pipeline loads: library stages, or
a package you install there.

The segmentation workspace's `scripts/publish.py` releases a trained
checkpoint with its base model, training data and training run in the model
card.
