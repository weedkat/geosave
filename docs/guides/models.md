# Models

Use the [`ml` extra](../get-started/install.md#extras) to build a model.
The examples run on random tensors without downloading weights. Choose
the shortest path that fits your model.

| Goal | Entry point |
| --- | --- |
| Train a built-in network | [`gs.create_torch_model` in Python](train.md#train-on-the-sample-pair) or the [workspace YAML](train.md#the-config) |
| Connect registered modules | [`Model.from_config`](#compose-a-model) |
| Add a computation to the network | [Write a module](#design-your-own-model) |
| Train a network from another package | [Configure the network](#use-a-third-party-model) |
| Run a detector and get boxes | [Run a detector](#run-a-detector) |

## What is available

Choose a [task factory](../reference/ml-torch.md) to compose modules, or
pass `architecture` and `architecture_args` to select a complete network.

You can call the task factory directly to see the settings for one task.
This uses the same recipe as `gs.create_torch_model("segmentation", ...)`.

```python
from geosave.ml.torch import create_segmentation_model

model = create_segmentation_model(
    encoder="resnet18",
    decoder="unet",
    in_channels=4,
    input_size=128,
    num_classes=9,
    pretrained=False,
    head_args={"dropout": 0.1},
)
```

The general `gs.create_torch_model` factory supports several tasks. Choose output channels
to match the classes or [measured variables](../reference/tasks.md#regressionsupervised).

```python
import geosave as gs
from geosave.ml.torch import models

segmenter = gs.create_torch_model("segmentation", in_channels=4, num_classes=9)
classifier = gs.create_torch_model("classification", num_classes=3)
regressor = gs.create_torch_model("regression", out_channels=1)

print(models.list_models())
print(models.list_modules())
```

`list_models()` lists complete architectures by task. For example,
`gs.create_torch_model("regression", architecture="ibm_granite_biomass", pretrained=True)`
loads Granite's weights. Prepare its six HLS S30 bands in the order in the
[module reference](../reference/modules.md).

`list_modules()` shows the TensorDict keys each module reads and writes.
Filter by family to browse decoders, then inspect a registered name to
see its constructor, documentation and possible neighbors.

```python
print(models.list_modules(family="decoder"))

info = models.describe_module("unet")
print(info)
print(info.before, info.after)
```

`before` and `after` match TensorDict keys. Check the shapes and dtypes of
the tensors as well. If two families use the same registered name, pass
`family="decoder"` to select the decoder.

`required_args` includes every constructor parameter without a default.
For example, `Unet` requires `pyramid_channels` and `pyramid_strides`.
An earlier encoder can publish both attributes. The builder fills matching
arguments you omit, including optional ones. Explicit values take precedence.

Print the model to see its forward pass, published values and parameter
counts. Select an individual module to inspect its PyTorch layers.

```python
print(segmenter)
print(segmenter["head"])
```

Compare [encoder inputs and published weights](../reference/modules.md#encoder-inputs).
Use `small_cnn` for lightweight tests.

### Choose encoder weights

Call [`list_encoder_weights()`](../reference/ml-torch.md#geosave.ml.torch.list_encoder_weights)
to see all named variants, or pass an encoder name to narrow the table.
The `default` column marks the variant used when you omit `encoder_weights`.

```python
print(models.list_encoder_weights("dinov3"))

segmenter = gs.create_torch_model(
    "segmentation",
    encoder="dinov3",
    encoder_weights="vit_small_patch16_dinov3.lvd1689m",
    in_channels=4,
    num_classes=9,
)
```

Here `encoder_weights` selects DINOv3 Small. The model starts with random
parameters. Set `pretrained=True` to load a published checkpoint. Some
variants have no checkpoint. For example, only `clay_v15_large` supports
pretrained weights among the Clay variants. Encoders without named variants,
such as `small_cnn`, return an empty table.

## Compose a model

`gs.create_torch_model` returns a `Model`, a named
`TensorDictSequential` with GeoSave raster readers and release support.
All modules work on the same TensorDict. For example, an encoder writes
`pyramid`, a decoder reads it and writes `feature_map`, and the head
writes `logits`. Any later module can read a key that is already present.

Use keyword arguments to get the final prediction. Pass a TensorDict
to keep the input and selected output together.

```python
import torch
from tensordict import TensorDict

model = gs.create_torch_model("segmentation", encoder="small_cnn", input_size=64).eval()
image = torch.rand(2, 3, 64, 64)

with torch.no_grad():
    logits = model(image=image)
    batch = TensorDict({"image": image}, batch_size=[2])
    model(batch)
    torch.testing.assert_close(batch["logits"], logits)

print(model.in_keys, model.out_keys)
```

```text
['image'] ['logits']
```

Use `model["encoder"]` to access a module or select a subsequence to
inspect intermediate values. Built-in encoders store an ordered sequence of
feature maps in `pyramid`. Transformer encoders also store `prefix_tokens`
in the same order. TensorDict calls a nested structure of Python containers
and tensors a *PyTree*.

```python
features = model.select_subsequence(out_keys=["pyramid"])
features(batch)

# Slice the batch first, then recover the sequence of feature maps.
pyramid = batch[:1]["pyramid"].to_pytree()
assert len(pyramid) == 4
assert pyramid[0].shape == (1, 16, 16, 16)
```

For a custom encoder, store a list or tuple of maps in `pyramid_channels`
order with `batch["pyramid"] = TensorDict.from_pytree(maps, batch_size=image.shape[:1])`.
This keeps each tensor available for batch slicing and device transfers.
In a decoder, use `batch["pyramid"].to_pytree()[0]` to read the first map.
Indexing the TensorDict itself selects a sample.

### Compose live modules

Pass instantiated modules to `Model` in execution order. TensorDict
tracks the keys each module reads and writes. A keyword call returns the last
module’s outputs by default.

```python
from geosave.ml.torch import Model
from geosave.ml.torch.models.modules import ClassificationHead, SmallCNN

encoder = SmallCNN(in_channels=4, input_size=128)
head = ClassificationHead(num_classes=10, pyramid_channels=encoder.pyramid_channels)

classifier = Model(
    modules={"encoder": encoder, "head": head},
)
assert classifier["encoder"] is encoder
assert classifier.config["modules"]["head"] == head.to_config()
```

Each `Module` records the arguments passed to its constructor. Its
`to_config()` returns the class path and constructor arguments.
`classifier.config` reads those entries from the live sequence.
Use `selected_out_keys=["pyramid", "logits"]` to return intermediate
features alongside the logits. The release preserves that selection.

### Share constructor arguments

The task factories use `ModelBuilder` to pass values between constructors.
For example, the encoder publishes `pyramid_channels` for the classification
head. Each `add` takes a name, a module class and its constructor arguments.
Only values published by a module carry over to later constructors.
Explicit arguments take precedence, including `None`.

```python
from geosave.ml.torch import ModelBuilder

builder = ModelBuilder()
builder.add("encoder", SmallCNN, in_channels=4, input_size=128)
builder.add("head", ClassificationHead, num_classes=10)
classifier = builder.build()

head_args = classifier.config["modules"]["head"]["init_args"]
assert head_args["pyramid_channels"] == classifier.module["encoder"].pyramid_channels

rebuilt = Model.from_config(classifier.config)
assert rebuilt.config == classifier.config
```

`build()` passes the named modules and selected outputs to `Model`.
Omit `selected_out_keys` to return the last module’s outputs.
`from_config` rebuilds the architecture. Use `save_pretrained` and
`from_pretrained` to [restore learned weights as well](release.md).
Use named, JSON-serializable constructor parameters for custom modules.

### Connect modules from a configuration

This example uses the [sample pair's](train.md#train-on-the-sample-pair)
four bands, ten classes and 128 × 128 chips. Pass a batch of two chips
and expect ten logit bands per chip.

```python
import torch

from geosave.ml.torch import Model

model = Model.from_config({
    "modules": {
        "encoder": {
            "class_path": "geosave.ml.torch.models.modules.DINOv3",
            "init_args": {
                "weights": "vit_small_patch16_dinov3.lvd1689m",
                "in_channels": 4,
                "input_size": 128,
            },
        },
        "decoder": {"class_path": "geosave.ml.torch.models.modules.Unet"},
        "head": {
            "class_path": "geosave.ml.torch.models.modules.DenseHead",
            "init_args": {"out_channels": 10},
        },
    },
})

logits = model(image=torch.rand(2, 4, 128, 128))
assert logits.shape == (2, 10, 128, 128)
print(logits.shape)
```

```text
torch.Size([2, 10, 128, 128])
```

The configuration mirrors the constructor. `modules` holds the ordered
module recipes and `selected_out_keys` belongs to the whole model.
TensorDict runs modules in order. The encoder writes `pyramid`, which the
decoder reads. The decoder writes `feature_map`, which the head reads.
The encoder supplies its channel counts to the decoder automatically.
A decoder can also read the original image. TensorDict includes any key
that no earlier module writes in `model.in_keys`. Check these keys to see
what the caller must supply.

Here `weights` selects the DINOv3 architecture. Add `"pretrained": True`
to its `init_args` to load the selected weights. With this RGB checkpoint,
put red, green and blue first to match the original channels. Set the band
order with [`SelectBands`](preprocessing.md) before training and keep it in the release.

## Register a model or module

Choose a [registry](../reference/modules.md#registries) by component role
or task. Import the defining module before selecting its registered name.
Here the encoder is registered as `tiny` and selected with `encoder="tiny"`.

```python
from geosave.ml.torch.models.modules import SmallCNN

@models.ENCODER.register("tiny")
class TinyEncoder(SmallCNN):
    def __init__(self, in_channels: int = 3, input_size: int = 224):
        super().__init__(in_channels, input_size, width=8)

model = gs.create_torch_model("segmentation", encoder="tiny")
print(model.config["modules"]["encoder"])
```

For a custom head or wiring, use `Registry.config` to build each entry
of a model directly. The task builders select their own default heads.

```python
custom = models.Model.from_config({
    "modules": {
        "encoder": models.ENCODER.config("tiny", in_channels=4),
        "decoder": models.DECODER.config("unet"),
        "head": models.HEAD.config("dense", out_channels=3),
    },
})
```

For releases,
define custom classes in an importable package so other processes can
reconstruct them. Notebook classes are only available in the defining session.

See [constructor settings](../reference/modules.md#constructor-settings)
for how factory arguments and published dimensions reach each module.

## Design your own model

[Notebook 03](../examples/03_model.md) connects a custom encoder and decoder
to the built-in head. For a smaller change, this module appends NDVI to four reflectance bands before the encoder.
The sample uses `red, green, blue, nir`, so the zero-based indexes are
0 and 3. For the workspace order `B02, B03, B04, B08`, use 2 and 3.
Compute the index before normalization. The encoder now takes five channels.

```python
import torch
from tensordict.nn import dispatch

from geosave.ml.torch import Model, Module


class AddNdvi(Module):
    in_keys = ["image"]
    out_keys = ["image"]

    def __init__(self, red: int, nir: int) -> None:
        super().__init__()
        self.red = red
        self.nir = nir

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict):
        image = tensordict["image"]
        red = image[:, [self.red]]
        nir = image[:, [self.nir]]
        ndvi = (nir - red) / (nir + red + 1e-6)
        tensordict["image"] = torch.cat([image, ndvi], dim=1)
        return tensordict


model = Model.from_config({
    "modules": {
        "add_ndvi": {"class_path": f"{__name__}.AddNdvi", "init_args": {"red": 0, "nir": 3}},
        "encoder": {
            "class_path": "geosave.ml.torch.models.modules.DINOv3",
            "init_args": {
                "weights": "vit_small_patch16_dinov3.lvd1689m",
                "in_channels": 5,
                "input_size": 128,
            },
        },
        "decoder": {"class_path": "geosave.ml.torch.models.modules.Unet"},
        "head": {
            "class_path": "geosave.ml.torch.models.modules.DenseHead",
            "init_args": {"out_channels": 10},
        },
    },
})

logits = model(image=torch.rand(2, 4, 128, 128))
assert logits.shape == (2, 10, 128, 128)
print(logits.shape)
```

```text
torch.Size([2, 10, 128, 128])
```

Use `@dispatch(auto_batch_size=False)` on `forward` to support direct keyword
calls such as `add_ndvi(image=image)`. This keeps TensorDict from treating
the channel and spatial dimensions as batch dimensions. A `Model` passes
the shared TensorDict directly to each module.

A `Module` inherits from `TensorDictModuleBase`. Its `init_args` record the
constructor arguments supplied by the caller and builder. Its class-level `in_keys`
and `out_keys` also appear in the catalog. Here `AddNdvi` updates `image`
so the encoder receives five bands under its usual key.

## Use a third-party model

Pass an initialized PyTorch network to `Module.wrap`. Supply
the inputs in positional argument order and the outputs in return order.
The step uses the network's existing parameters.

```python
import segmentation_models_pytorch as smp
import torch

from geosave.ml.torch import Model, Module

network = smp.Unet(
    encoder_name="resnet18",
    encoder_weights=None,
    in_channels=4,
    classes=10,
)

segmenter = Module.wrap(
    network,
    in_keys=["image"],
    out_keys=["logits"],
)
model = Model({"net": segmenter})

logits = model(image=torch.rand(2, 4, 128, 128))
assert logits.shape == (2, 10, 128, 128)
print(logits.shape)
```

```text
torch.Size([2, 10, 128, 128])
```

Pass this model to `SemSegModule(model, num_classes=10, nodata=255)`.
The [release](release.md#release-a-custom-model) records the class path,
constructor arguments and input mapping. A wrapped network must expose its
constructor arguments through a public `config` mapping or `to_config()`
method to support reconstruction. SMP supplies `config`. Use
`encoder_weights=None` to reconstruct it offline.

For a wrapped encoder, pass `published={"feature_channels": 32}` when its
output has 32 channels. Add that initialized step with
`builder.add("encoder", encoder)` before adding a head that takes
`feature_channels`. The release keeps those published values.

For a custom model that will be shared, put its class in an importable
package. The [development guide](develop.md) shows how to train a
custom class by import path and check the [release](release.md).

## Start Lightning training from existing weights

Use a compatible model to initialise a new training run. This
example loads the [sample segmentation pipeline](train.md#train-on-the-sample-pair).
Keep the input bands and class IDs in their trained order.

```python title="With the local sample-pipeline release"
from geosave.ml import AutoPipeline
from geosave.ml.torch.tasks.segmentation.supervised import SemSegModule

pipeline = AutoPipeline.from_pretrained("sample-pipeline")
module = SemSegModule(pipeline.model, num_classes=len(pipeline.class_map), nodata=pipeline.nodata)
```

For a Hugging Face repository containing a standalone model, pass the repository ID to
`Model.from_pretrained`. For a complete GeoSave pipeline, use
`AutoPipeline.from_pretrained(repo_id).model`. To resume the optimizer and
training step as well, [resume from the Lightning checkpoint](train.md#resume-training).

For a third-party checkpoint, use its library's loader in an importable
module. A `pretrained` constructor argument lets the module fetch the
upstream weights during initialisation. For a custom GeoSave `Module` that downloads
weights this way, declare `config_overrides = {"pretrained": False}` on
the class. The live module keeps the original request in `init_args`.
`to_config()` applies the override to the saved recipe so reloading uses
the released weights without fetching the upstream checkpoint again.

## Run a detector

A detection model returns a list with one dictionary per chip. Each
dictionary holds `boxes` in pixel-edge coordinates `(xmin, ymin, xmax, ymax)`,
`labels` as class IDs and `scores` as probabilities. An image with no
detections has tensors of shape `(0, 4)`, `(0,)` and `(0,)`.

The built-in Faster R-CNN consumes RGB images scaled to [0, 1]. It
converts the zero-based class IDs to Torchvision's foreground labels for
training and converts predictions back. Call `model["detector"].losses(image, targets)`
in training mode with one dictionary of boxes and labels per chip.

```python
detector = gs.create_torch_model("detection", num_classes=2, input_size=64)
detector.eval()
with torch.inference_mode():
    predictions = detector(image=torch.rand(1, 3, 64, 64))
assert {"boxes", "labels", "scores"} <= predictions[0].keys()
```

This example checks the interface with random weights. Train the detector
before interpreting its predictions.

Use the detector directly for chip coordinates. Object detection is
unsupported in the prediction pipeline.
