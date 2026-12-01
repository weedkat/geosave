# Models

Pick pretrained geospatial modules by name, compose them into a model chain,
or design your own module. Needs the `ml` extra.

## What is available

```python
from geosave.ml.torch import list_models

list_models()[["forward", "requires"]]
```

```text
                                                                       forward                 requires
family   name
encoder  clay                                 forward(image) -> pyramid, prefix_tokens  in_channels, waves, gsd
         clay_tl        forward(image, centroid, week, hour) -> pyramid, prefix_tokens  in_channels, waves, gsd
         dinov3                               forward(image) -> pyramid, prefix_tokens
         dinov3_embedding                                  forward(image) -> embedding
         prithvi                              forward(image) -> pyramid, prefix_tokens
         prithvi_tl  forward(image, centroid, year, day_of_year) -> pyramid, prefix_tokens
         small_cnn                                           forward(image) -> pyramid
decoder  dpt                            forward(pyramid, prefix_tokens) -> feature_map
         unet                                          forward(pyramid) -> feature_map
head     classification                                     forward(pyramid) -> logits  num_classes
         regression                                     forward(feature_map) -> logits    variables
         segmentation                                   forward(feature_map) -> logits  num_classes
monolith ibm_granite_biomass                                 forward(image) -> biomass
```

`forward` shows the values a module reads and writes; `requires` lists the
constructor arguments you must give. Encoders wrap published weights:

| Encoder | Weights | Reads |
| --- | --- | --- |
| `prithvi`, `prithvi_tl` | IBM–NASA Prithvi EO 1.0 and 2.0 (HLS bands, one or more frames) | image; `_tl` adds location and date |
| `clay`, `clay_tl` | Clay v1 (any bands with known wavelengths and resolution) | image; `_tl` adds location and time |
| `dinov3`, `dinov3_embedding` | Meta DINOv3 (RGB, extended to more bands) | image |
| `small_cnn` | none; a small baseline for CPU experiments | image |

## Compose a chain

```python
import torch

from geosave.ml.torch import ModelChain

model = ModelChain.from_config({
    "encoder": {"name": "small_cnn", "init_args": {"in_channels": 4, "input_size": 128}},
    "decoder": {"name": "unet"},
    "head": {"name": "segmentation", "init_args": {"num_classes": 10}},
})
model(image=torch.rand(2, 4, 128, 128)).shape
```

```text
torch.Size([2, 10, 128, 128])
```

The chain runs modules in the order written, passing values by name: the
encoder's `pyramid` feeds the decoder, its `feature_map` feeds the head. The
encoder also hands its channel counts to the decoder, so you only give what
`requires` lists. A misconfigured chain fails before any weights download.

Swap `small_cnn` for `{"name": "prithvi", "init_args": {"pretrained": True, ...}}`
to start from pretrained features; the decoder and head stay the same.

## Design your own model

A module is an `nn.Module` with a typed `forward` and a `returns` attribute
naming its outputs. Register it, and it composes with the library's modules:

```python
from torch import nn

from geosave.ml.torch import MODULES
from geosave.ml.torch.typing import Image


@MODULES.register("add_ndvi")
class AddNdvi(nn.Module):
    returns = ("image",)

    def __init__(self, red: int, nir: int) -> None:
        super().__init__()
        self.red = red
        self.nir = nir

    def forward(self, image: Image) -> Image:
        red, nir = image[:, [self.red]], image[:, [self.nir]]
        return torch.cat([image, (nir - red) / (nir + red + 1e-6)], dim=1)


model = ModelChain.from_config({
    "add_ndvi": {"name": "add_ndvi", "init_args": {"red": 0, "nir": 3}, "outputs": ["image_ndvi"]},
    "encoder": {
        "name": "small_cnn",
        "init_args": {"in_channels": 5, "input_size": 128},
        "inputs": ["image_ndvi"],
    },
    "decoder": {"name": "unet"},
    "head": {"name": "segmentation", "init_args": {"num_classes": 10}},
})
model(image=torch.rand(2, 4, 128, 128)).shape
```

```text
torch.Size([2, 10, 128, 128])
```

`inputs` and `outputs` rename the values a module reads and writes, which is
how branches form: two encoders reading `s1` and `s2`, and a fusion module
reading both. The chain checks every connection against the type hints
(`Image`, `FeatureMap`, … in `geosave.ml.torch.typing`) when it is built.
`model.to_mermaid()` draws the graph.

**Next:** [train it](train.md), or [release it](release.md).
