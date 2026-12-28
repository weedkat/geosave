# Models

Use the [`ml` extra](../get-started/install.md#extras) to build a model.
The examples run on random tensors without downloading weights. Choose
the shortest path that fits your model.

| Goal | Entry point |
| --- | --- |
| Train a built-in network | [`gs.create_torch_model` in Python](train.md#train-on-the-sample-pair) or the [workspace YAML](train.md#the-config) |
| Connect registered modules | [`ModelBuilder`](#compose-a-model) |
| Add a computation to the network | [Write a module](#design-your-own-model) |
| Train a network from another package | [Configure the network](#use-a-third-party-model) |
| Run a detector and get boxes | [Run a detector](#run-a-detector) |

## What is available

Choose a [task factory](../reference/ml-torch.md) to compose modules, or
pass `architecture` and `architecture_args` to return a complete network directly.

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
The `inputs` column lists required keys. The `opt_inputs` column lists optional
keys such as PrithviTL's coordinates. Only required keys constrain connections.
Filter by family to browse decoders, then inspect a registered name to
see its constructor, documentation and possible neighbors.

```python
print(models.list_modules(family="decoder"))
print(models.describe_module("prithvi_tl").opt_inputs)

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

`gs.create_torch_model` returns a GeoSave `Module`. A composed module uses
TensorDict to connect the values returned by each child's `forward` to
the arguments of later children. An encoder returns `pyramid`, a decoder
consumes it and returns `feature_map`, and a head returns `logits`.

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

Call the encoder directly to inspect its features. Built-in encoders
return a pyramid of feature maps in `pyramid_channels` order. Transformer
encoders also return `prefix_tokens`.

```python
pyramid = model["encoder"](image)
maps = pyramid[:1].to_pytree()
assert len(maps) == 4
assert maps[0].shape == (1, 16, 16, 16)
```

A custom encoder can return `TensorDict.from_pytree(maps, batch_size=image.shape[:1])`.
Batch slicing and device transfers then apply to every level.

### Compose live modules

Add initialized modules to `ModelBuilder` in execution order. TensorDict
tracks the keys each module reads and writes. A keyword call returns the last
module’s outputs by default.

```python
from geosave.ml.torch import ModelBuilder, Module
from geosave.ml.torch.models.modules import ClassificationHead, SmallCNN

encoder = SmallCNN(in_channels=4, input_size=128)
head = ClassificationHead(num_classes=10, pyramid_channels=encoder.pyramid_channels)

builder = ModelBuilder()
builder.add("encoder", encoder)
builder.add("head", head)
classifier = builder.build()

assert classifier["encoder"] is encoder
recipe = classifier.to_config()
assert recipe["modules"]["head"] == head.to_config()

# Rebuild a single module from its resolved constructor arguments.
new_head = Module.from_config(head.to_config())
assert new_head.to_config() == head.to_config()
```

A standalone `Module` records the arguments passed to its constructor. Its
`to_config()` returns the class path and constructor arguments.
`classifier.to_config()` collects the ordered recipes and selected outputs.
The same recipe is available through `classifier.config`.
Call `builder.build(selected_out_keys=["pyramid", "logits"])` to return
intermediate features alongside the logits. The release preserves that selection.

A built model can itself be a step. A nested model passes the latest
value of each published name to the next constructor, just as its individual
steps would. Use `model.named_parameters()` to inspect optimizer names.
For example, `operation.module.encoder.*` selects a native encoder.

### Share constructor arguments

The task factories use `ModelBuilder` to pass values between constructors.
For example, the encoder publishes `pyramid_channels` for the classification
head. Each `add` takes a name, a module class and its constructor arguments.
Only values published by a module carry over to later constructors.
Explicit arguments take precedence, including `None`.

```python
builder = ModelBuilder()
builder.add("encoder", SmallCNN, in_channels=4, input_size=128)
builder.add("head", ClassificationHead, num_classes=10)
classifier = builder.build()

head_args = classifier.config["modules"]["head"]["init_args"]
assert head_args["pyramid_channels"] == classifier["encoder"].pyramid_channels

rebuilt = Module.from_config(classifier.to_config())
assert rebuilt.to_config() == classifier.to_config()
```

`build()` returns a `Module`. When all children are already initialized,
you can compose them directly with `Module({"encoder": encoder, "head": head})`.
Use a composed module as a child to nest a group of steps.

Omit `selected_out_keys` to return the last module’s outputs.
`from_config` rebuilds the architecture. Use `save_pretrained` and
`from_pretrained` to [restore learned weights as well](release.md).
Use named, JSON-serializable constructor parameters for custom modules.

### Rebuild from a configuration

The builder resolves constructor arguments once. Each child recipe stores
its own `class_path` and `init_args`. A composition stores `modules` in
execution order and `selected_out_keys`. Load only trusted recipes.

```python
from geosave.ml.torch.models.modules import DINOv3, DenseHead, Unet

builder = ModelBuilder()
builder.add("encoder", DINOv3, weights="vit_small_patch16_dinov3.lvd1689m",
            in_channels=4, input_size=128)
builder.add("decoder", Unet)
builder.add("head", DenseHead, out_channels=10)
recipe = builder.build().to_config()

model = Module.from_config(recipe)
logits = model(image=torch.rand(2, 4, 128, 128))
assert logits.shape == (2, 10, 128, 128)
```

TensorDict runs modules in order. The encoder writes `pyramid`, which the
decoder reads. The decoder writes `feature_map`, which the head reads.
The encoder supplies its channel counts to the decoder automatically.
A decoder can also read the original image. TensorDict includes any key
that no earlier module writes in `model.in_keys`. Check `model.required_in_keys`
for the inputs a caller must supply.

For example, PrithviTL accepts these inputs.

| Input | Shape | Source |
| --- | --- | --- |
| `image` | `(B, C, H, W)` or `(B, T, C, H, W)` | Required raster |
| `temporal_coords` | `(B, T, 2)` | Year and zero-based day of year |
| `location_coords` | `(B, 2)` | Latitude and longitude in degrees |

A GeoTensor supplies both coordinates from its grid and dates. With plain
pixels, pass either coordinate tensor by name or include it in the TensorDict.

Here `weights` selects the DINOv3 architecture. Pass `pretrained=True`
to the builder to load the selected weights. With this RGB checkpoint,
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

Use the registry to look up a class when building a custom model.

```python
builder = ModelBuilder()
builder.add("encoder", models.ENCODER["tiny"], in_channels=4)
builder.add("decoder", models.DECODER["unet"])
builder.add("head", models.HEAD["dense"], out_channels=3)
custom = builder.build()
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

from geosave.ml.torch import ModelBuilder, Module


class AddNdvi(Module):
    in_keys = ["image"]
    out_keys = ["image"]

    def __init__(self, red: int, nir: int) -> None:
        super().__init__()
        self.red = red
        self.nir = nir

    def forward(self, image):
        red = image[:, [self.red]]
        nir = image[:, [self.nir]]
        ndvi = (nir - red) / (nir + red + 1e-6)

        return torch.cat([image, ndvi], dim=1)


builder = ModelBuilder()
builder.add("add_ndvi", AddNdvi, red=0, nir=3)
builder.add("encoder", SmallCNN, in_channels=5, input_size=128)
builder.add("decoder", Unet)
builder.add("head", DenseHead, out_channels=10)
model = builder.build()

logits = model(image=torch.rand(2, 4, 128, 128))
assert logits.shape == (2, 10, 128, 128)
print(logits.shape)
```

```text
torch.Size([2, 10, 128, 128])
```

Implement an ordinary PyTorch `forward`. List required arguments in
`in_keys`, followed by optional arguments with default `None` in
`opt_in_keys`. Return one value or a tuple in `out_keys` order.
Here `AddNdvi(0, 3)(image)` returns the five-band tensor directly.
During composition, the encoder receives it under the original `image` key.

## Use a third-party model

Use `Module(network, in_keys=..., out_keys=...)` for an initialized PyTorch network. Supply
the inputs in positional argument order and the outputs in return order.
The step uses the network's existing parameters. For each `GeoTensor` input,
GeoSave passes its pixel tensor to the network. Other steps can still
read the original grid and dates. Plain tensors pass through unchanged.

```python
import segmentation_models_pytorch as smp
import torch

from geosave.ml.torch import Module

args = dict(encoder_name="resnet18", encoder_weights=None, in_channels=4, classes=10)
model = Module(smp.Unet(**args), in_keys=["image"], out_keys=["logits"], init_args=args)

logits = model(image=torch.rand(2, 4, 128, 128))
assert logits.shape == (2, 10, 128, 128)
print(logits.shape)
```

```text
torch.Size([2, 10, 128, 128])
```

Pass this model to `SemSegModule(model, num_classes=10, nodata=255)`.
The [release](release.md#release-a-custom-model) records the class path,
constructor arguments and key names. To save a third-party network,
pass its JSON-compatible constructor arguments as `init_args`. Use `{}`
for a parameterless constructor. Weights are saved separately.

```python
args = {"in_features": 4, "out_features": 2, "bias": False}
projection = torch.nn.Linear(**args)
model = Module(projection, in_keys=["features"], out_keys=["logits"], init_args=args)
model.save_pretrained("projection")

restored = Module.from_pretrained("projection", local_files_only=True)
features = torch.randn(3, 4)
torch.testing.assert_close(restored(features=features), projection(features))
```

The builder reads `Published` attributes from the network inside the wrapper.
For example, an encoder that declares `feature_channels: Published[int]`
can supply that argument to the next head. The release records those values.

For a custom model that will be shared, put its class in an importable
package. The [development guide](develop.md) shows how to train a
custom class by import path and check the [release](release.md).

## Start Lightning training from existing weights

Use a compatible model to initialise a new training run. This
example loads the [sample segmentation pipeline](train.md#train-on-the-sample-pair).
Keep the input bands and class IDs in their trained order.

```python title="With the local sample-pipeline release"
from geosave.ml.torch import SegmentationPipeline
from geosave.ml.torch.tasks.segmentation.supervised import SemSegModule

pipeline = SegmentationPipeline.from_pretrained("sample-pipeline")
module = SemSegModule(pipeline.model, num_classes=len(pipeline.class_map), nodata=pipeline.nodata)
```

For a Hugging Face repository containing a standalone model, pass the repository ID to
`Module.from_pretrained`. For a complete GeoSave pipeline, use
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
training and converts predictions back. Call `detector.losses(image, targets)`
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
