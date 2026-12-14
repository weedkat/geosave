# Models

Use the [`ml` extra](../get-started/install.md#extras) to build a model.
The examples run on random tensors without downloading weights. Choose
the shortest path that fits your model.

| Goal | Entry point |
| --- | --- |
| Train a built-in encoder and decoder for segmentation | [`EncoderDecoderConfig` in Python](train.md#train-on-the-sample-pair) or the [workspace YAML](train.md#the-config) |
| Connect registered modules or change input names | [`ModelChain.from_config`](#compose-a-chain) |
| Add a computation to the network | [Register a module](#design-your-own-model) |
| Train a network from another package | [Use its import path](#use-a-third-party-model) |
| Run a detector and get polygons | [Use a detector in a model chain](#use-a-detector-in-a-model-chain) |

## What is available

```python
from geosave.ml.torch import list_modules

modules = list_modules()
modules[["requires"]]
```

```text
                                             requires
family   name
encoder  clay                 in_channels, waves, gsd
         clay_tl              in_channels, waves, gsd
         dinov3
         dinov3_embedding
         prithvi
         prithvi_tl
         small_cnn
decoder  dpt
         unet
head     classification                   num_classes
         regression                         variables
         segmentation                     num_classes
monolith ibm_granite_biomass
```

`requires` lists constructor arguments callers supply. Other arguments
can come from defaults or upstream modules. `inputs` and `outputs` name
the values a module reads and writes. `forward` shows their types.

```python
modules.loc[("decoder", "dpt"), ["inputs", "outputs"]]
```

```text
inputs     pyramid, prefix_tokens
outputs               feature_map
Name: (decoder, dpt), dtype: object
```

`list_modules("dpt")` shows which modules can run immediately before or
after the DPT decoder. Connected values must share a name and type.
The encoders below wrap published weights.

| Encoder | Weights | Reads |
| --- | --- | --- |
| `prithvi`, `prithvi_tl` | IBM–NASA Prithvi EO 1.0 and 2.0 (HLS bands, one or more frames) | Image. `_tl` adds location and date. |
| `clay`, `clay_tl` | Clay v1 (bands with known wavelengths and resolution) | Image. `_tl` adds location and time. |
| `dinov3`, `dinov3_embedding` | Meta DINOv3 (RGB, extended to more bands) | image |

Use `small_cnn` with `unet` for a small network trained from scratch.
See the [module reference](../reference/modules.md) for constructor options.

## Compose a chain

This example uses the [sample pair's](train.md#train-on-the-sample-pair)
four bands, ten classes and 128 × 128 chips. Pass a batch of two chips
and expect ten logit bands per chip.

```python
import torch

from geosave.ml.torch import ModelChain

model = ModelChain.from_config({
    "encoder": {
        "name": "dinov3",
        "init_args": {
            "weights": "vit_small_patch16_dinov3.lvd1689m",
            "in_channels": 4,
            "input_size": 128,
        },
    },
    "decoder": {"name": "unet"},
    "head": {"name": "segmentation", "init_args": {"num_classes": 10}},
})

logits = model(image=torch.rand(2, 4, 128, 128))
assert logits.shape == (2, 10, 128, 128)
print(logits.shape)
```

```text
torch.Size([2, 10, 128, 128])
```

The chain runs modules in order. The encoder writes `pyramid`, which the
decoder reads. The decoder writes `feature_map`, which the head reads.
The encoder supplies its channel counts to the decoder automatically.
GeoSave checks named connections before constructing the modules.

Here `weights` selects the DINOv3 architecture. Add `"pretrained": True`
to its `init_args` to load the selected weights. With this RGB checkpoint,
put red, green and blue first to match the original channels. Set the band
order in the [ingestor](pipeline.md#ingestion-options) before training.

## Design your own model

This module appends NDVI to four reflectance bands before the encoder.
The sample uses `red, green, blue, nir`, so the zero-based indexes are
0 and 3. For the workspace order `B02, B03, B04, B08`, use 2 and 3.
Compute the index before normalization. The encoder now takes five channels.

```python
import torch
from torch import nn

from geosave.ml.torch import MODULES, ModelChain
from geosave.ml.torch.typing import Image


@MODULES.register("add_ndvi")
class AddNdvi(nn.Module):
    inputs = ("image",)
    outputs = ("image_ndvi",)

    def __init__(self, red: int, nir: int) -> None:
        super().__init__()
        self.red = red
        self.nir = nir

    def forward(self, image: Image) -> Image:
        red = image[:, [self.red]]
        nir = image[:, [self.nir]]
        ndvi = (nir - red) / (nir + red + 1e-6)
        return torch.cat([image, ndvi], dim=1)


model = ModelChain.from_config({
    "add_ndvi": {"name": "add_ndvi", "init_args": {"red": 0, "nir": 3}},
    "encoder": {
        "name": "dinov3",
        "init_args": {
            "weights": "vit_small_patch16_dinov3.lvd1689m",
            "in_channels": 5,
            "input_size": 128,
        },
        "inputs": ["image_ndvi"],
    },
    "decoder": {"name": "unet"},
    "head": {"name": "segmentation", "init_args": {"num_classes": 10}},
})

logits = model(image=torch.rand(2, 4, 128, 128))
assert logits.shape == (2, 10, 128, 128)
print(logits.shape)
```

```text
torch.Size([2, 10, 128, 128])
```

An entry's `inputs` and `outputs` override the names its class declares.
Here the encoder reads `image_ndvi`. You can also name separate branches,
such as two encoders reading `s1` and `s2` and a fusion module reading
both pyramids. Annotate each `forward` argument and return value with
types such as `Image` or `FeatureMap` from `geosave.ml.torch.typing`
to check connections. `model.to_mermaid()` returns the graph as text.

## Use a third-party model

Use `class_path` to import an `nn.Module` and name its inputs and
outputs in the entry. Each `forward` argument must be required. A
parameter or return value without a type hint is treated as `Any`.
This example needs `segmentation_models_pytorch` in the environment.

```python
import torch

from geosave.ml.torch import ModelChain

model = ModelChain.from_config({
    "net": {
        "class_path": "segmentation_models_pytorch.Unet",
        "init_args": {
            "encoder_name": "resnet18",
            "encoder_weights": None,
            "in_channels": 4,
            "classes": 10,
        },
        "inputs": ["image"],
        "outputs": ["logits"],
    },
})

logits = model(image=torch.rand(2, 4, 128, 128))
assert logits.shape == (2, 10, 128, 128)
print(logits.shape)
```

```text
torch.Size([2, 10, 128, 128])
```

The chain's `config.json` records the class path and constructor arguments.

For a custom model that will be shared, put its class in an importable
package. If you register it by name, import that package before loading a
saved chain. The [development guide](develop.md) shows how to train a
custom class by import path and check the [release](release.md).

## Start Lightning training from existing weights

Use a compatible model chain to initialise a new training run. This
example loads the [area classifier](train.md#train-an-image-classifier).
Keep the input bands and class IDs in their trained order.

```python title="With the local area-classifier release"
from geosave.ml.torch import ModelChain
from geosave.ml.torch.tasks.classification.supervised import ClassificationModule

model = ModelChain.from_pretrained("area-classifier/model")
module = ClassificationModule(model, num_classes=2)
```

For a Hugging Face repository with the chain's `config.json` and
`model.safetensors` at its root, pass the repository ID to
`ModelChain.from_pretrained`. For a complete GeoSave pipeline, use
`Pipeline.from_pretrained(repo_id).model`. To resume the optimizer and
training step as well, use the Lightning checkpoint.

For a third-party checkpoint, use its library's loader in an importable
module. A `pretrained` constructor argument lets the module fetch the
upstream weights during initialisation. GeoSave records `pretrained=False`
when releasing the chain and restores its saved weights on reload.

## Use a detector in a model chain

A detection chain returns a list with one dictionary per chip. Each
dictionary holds `boxes` in pixel-edge coordinates `(xmin, ymin, xmax, ymax)`,
`labels` as class IDs and `scores` as probabilities. An image with no
detections has tensors of shape `(0, 4)`, `(0,)` and `(0,)`.

Here is an example for a [workspace](train.md#create-a-workspace). Put
the module in an importable package with a `modules/__init__.py` file.
The [Torchvision detector](https://docs.pytorch.org/vision/0.26/models/generated/torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn.html)
reserves label zero for background. The module converts between that
convention and the zero-based class map. Its `forward` accepts only the
image, so targets stay out of `model.pixel_inputs`.

```python title="modules/buildings.py"
import torch
from torch import nn
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn

from geosave.ml.torch.typing import Image


class Buildings(nn.Module):
    inputs = ("image",)
    outputs = ("detections",)

    def __init__(self, num_classes: int, input_size: int):
        super().__init__()
        self.network = fasterrcnn_mobilenet_v3_large_fpn(
            weights=None,
            weights_backbone=None,
            num_classes=num_classes + 1,
            min_size=input_size,
            max_size=input_size,
        )

    def forward(self, image: Image) -> list[dict[str, torch.Tensor]]:
        predictions = self.network(list(image))
        for item in predictions:
            item["labels"] = item["labels"] - 1
        return predictions

    def losses(self, image, targets):
        annotations = []
        for target in targets:
            annotations.append({
                "boxes": target["boxes"],
                "labels": target["labels"] + 1,
            })
        return self.network(list(image), annotations)
```

The example uses random weights to check the interface. Supply trained
weights before interpreting its predictions. For this single-module
chain, a custom Lightning training step can call
`model.detector.losses(image, targets)` and sum the loss values.
The pipeline runs the chain in evaluation mode.

If the chain includes upstream encoders or a fusion module, calling the
detector directly skips them. Run the full chain on the named inputs and
context, then compute the loss from its outputs and the targets when the
detector supports a separate loss.

```python title="With a three-band RGB Dataset named image, scaled to [0, 1]"
import geosave as gs
from geosave.ml import Pipeline, PipelineData
from geosave.ml.torch import DetectionPredictor, ModelChain

model = ModelChain.from_config({
    "detector": {
        "class_path": "modules.buildings.Buildings",
        "init_args": {"num_classes": 2, "input_size": 64},
    },
})
predictor = DetectionPredictor(
    {0: "barn", 1: "house"},
    chipping=gs.Chipping(64, overlap=16),
    score_threshold=0.5,
    iou_threshold=0.5,
)
pipeline = Pipeline(model, predictor)
objects = pipeline(PipelineData({"image": image}), device="cpu").prediction
objects.gs.to_geoparquet("buildings.parquet")
```

The predictor offsets chip boxes to the source grid, clips padding and
suppresses duplicate boxes within each class and date using intersection
over union. It transforms the four corners into the grid's CRS. The
GeoDataFrame holds one polygon per remaining detection, with `class_id`,
`class_name`, `score` and the observation bounds for dated inputs.
