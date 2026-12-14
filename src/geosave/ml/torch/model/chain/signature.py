"""Read a module class's forward signature: the values it takes and returns, with their hints."""

from __future__ import annotations

import inspect
import typing
from typing import Annotated, Any, TypeAliasType, get_args, get_origin, get_type_hints

from torch import nn


def read_forward_inputs(cls: type[nn.Module]) -> tuple[inspect.Parameter, ...]:
    """Return forward's parameters, `self` left out, each with its resolved type hint.

    A parameter without a hint, as in a third-party model such as
    `segmentation_models_pytorch.Unet.forward(x)`, takes `Any`: it reads any value.

    Raises:
        TypeError: A parameter has a default. An optional input would let a
            missing value pass silently; a module with another input set is
            another class.
    """
    hints = get_type_hints(cls.forward, include_extras=True)
    parameters = []
    for name, parameter in inspect.signature(cls.forward).parameters.items():
        if name == "self":
            continue
        if parameter.default is not parameter.empty:
            raise TypeError(
                f"{cls.__name__}.forward: {name!r} has a default; inputs are "
                "required, so declare another module for another input set"
            )
        parameters.append(parameter.replace(annotation=hints.get(name, Any)))
    return tuple(parameters)


def read_return_hint(cls: type[nn.Module]) -> Any:
    """Return forward's return type hint, `Annotated` metadata kept; `Any` when it has none."""
    return get_type_hints(cls.forward, include_extras=True).get("return", Any)


def read_return_hints(cls: type[nn.Module]) -> tuple[Any, ...]:
    """Return one type hint per value forward returns.

    A `tuple[...]` return hint gives one hint per member, in order; any other
    hint is one value.
    """
    returned = read_return_hint(cls)
    if get_origin(returned) is tuple:
        return get_args(returned)
    return (returned,)


def format_hint(hint: Any) -> str:
    """Format a hint by its description, such as `list[feature map (batch, channel, y, x)]` or `Tensor`."""
    if get_origin(hint) is list:
        return f"list[{format_hint(get_args(hint)[0])}]"
    if get_origin(hint) is typing.Union:
        members = []
        for member in get_args(hint):
            members.append(format_hint(member))
        return " | ".join(members)
    if get_origin(hint) is Annotated:
        return get_args(hint)[1]
    # A context type such as `Centroid[torch.Tensor]` is described by its alias.
    if isinstance(get_origin(hint), TypeAliasType):
        return format_hint(get_origin(hint).__value__)
    if get_origin(hint):
        return str(hint)
    return getattr(hint, "__name__", str(hint))


def format_forward(cls: type[nn.Module]) -> str:
    """Format forward with its type hints, as `forward(image: image (batch, band, y, x)) -> pyramid ...`."""
    parameters = []
    for parameter in read_forward_inputs(cls):
        parameters.append(f"{parameter.name}: {format_hint(parameter.annotation)}")

    returned = []
    for hint in read_return_hints(cls):
        returned.append(format_hint(hint))

    return f"forward({', '.join(parameters)}) -> {', '.join(returned)}"
