"""The tensor types modules in a `ModelChain` pass, and the contract of such a module.

A chain module is an `nn.Module` whose `forward` annotates every parameter
and its return: a `tuple[...]` return hint for several values, any other
hint for one. Every value in a chain has a name. A registered module class
declares them: `inputs`, one name per forward parameter, and `outputs`, one
per returned value. A `ModuleSpec` or a configuration entry overwrites them,
such as one encoder per sensor reading `s1` instead of `image`. The chain
checks each read against the type hint of the value it receives when it is
built, so annotate a custom module's forward with these types to connect it
to the library's modules.

Library modules name the values of these types alike, so any encoder
connects to any decoder reading what it writes:

    image          Image or ImageSeries
    pyramid        list[FeatureMap]
    prefix_tokens  list[PrefixTokens]
    embedding      Embedding
    feature_map    FeatureMap
    logits         class scores before normalization
    estimates      regression values, one channel per variable
    raw_outputs    per-pixel values in a task-independent dense head
    centroid, year, day_of_year, week, hour
                   context: `Centroid[torch.Tensor]`, ... from
                   `geosave.geodata.raster.context.typing`; the type selects its reader

Constructors put shared arguments before module-specific options. Encoders use
`weights`, `pretrained`, `checkpoint_path`, `in_channels`, `input_size`,
`out_indices` and `drop_path_rate`. Classification and segmentation heads use
`num_classes`. Regression heads take `variables`, one name per estimate.

Examples:
    >>> from geosave.ml.torch.typing import FeatureMap
    >>> class Decoder(nn.Module):
    ...     inputs = ("pyramid",)
    ...     outputs = ("feature_map",)
    ...     def forward(self, pyramid: list[FeatureMap]) -> FeatureMap: ...
    >>> MODULES.register("my_decoder")(Decoder)
"""

from typing import Annotated

import torch

Image = Annotated[torch.Tensor, "image (batch, band, y, x)"]
"""Prepared pixels a model reads, one band per channel."""

ImageSeries = Annotated[torch.Tensor, "image series (batch, time, band, y, x)"]
"""Prepared pixels of several dates a model reads, one band per channel."""

FeatureMap = Annotated[torch.Tensor, "feature map (batch, channel, y, x)"]
"""Features on a pixel grid, from an encoder level or a decoder."""

Embedding = Annotated[torch.Tensor, "embedding (batch, channel)"]
"""One pooled feature vector per image."""

PrefixTokens = Annotated[torch.Tensor | None, "prefix tokens (batch, token, channel)"]
"""A ViT level's class and register tokens; None for an encoder without them."""
