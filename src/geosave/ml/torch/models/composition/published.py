"""Values a module offers the modules built after it."""

from __future__ import annotations

from typing import Annotated, Any, TypeVar, get_args, get_origin, get_type_hints

import torch.nn as nn

_PUBLISHED = "geosave.published"

_T = TypeVar("_T")

Published = Annotated[_T, _PUBLISHED]
"""Mark a class attribute as readable by later modules during construction.

Annotate the attribute at class level. Its value stays a plain ``T``.
A builder supplies the latest published value to a matching named
constructor parameter when the caller omits it.

Examples:
    >>> class DINOv3(nn.Module):
    ...     pyramid_channels: Published[list[int]]
    ...     def __init__(self) -> None:
    ...         super().__init__()
    ...         self.pyramid_channels = [768] * 4
"""


def read_published_types(cls: type[nn.Module]) -> dict[str, Any]:
    """Return the names and types of published attributes, including inherited ones.

    Args:
        cls: Module class to inspect.

    Returns:
        Published attribute names mapped to their underlying types.
    """
    published = {}
    for name, hint in get_type_hints(cls, include_extras=True).items():
        if get_origin(hint) is Annotated and _PUBLISHED in get_args(hint)[1:]:
            published[name] = get_args(hint)[0]
    return published
