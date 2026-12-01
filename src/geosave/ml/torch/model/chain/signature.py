"""Read a module class's forward signature: the values it takes and returns, with their hints."""

from __future__ import annotations

import inspect
import typing
from typing import Annotated, Any, TypeGuard, get_args, get_origin, get_type_hints

from torch import nn

from geosave.ml.torch.typing import ChainModule


def read_forward_inputs(cls: type[nn.Module]) -> tuple[inspect.Parameter, ...]:
    """Return forward's parameters, `self` left out, each with its resolved type hint.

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
        parameters.append(parameter.replace(annotation=hints[name]))
    return tuple(parameters)


def read_return_hint(cls: type[nn.Module]) -> Any:
    """Return forward's return type hint, `Annotated` metadata kept."""
    return get_type_hints(cls.forward, include_extras=True)["return"]


def is_chain_module(cls: type[nn.Module]) -> TypeGuard[type[ChainModule]]:
    """Return whether a module class declares `returns`, as `ChainModule` requires."""
    return hasattr(cls, "returns")


def read_returns(cls: type[nn.Module]) -> dict[str, Any]:
    """Return each name in the class's `returns` mapped to its type hint.

    A `tuple[...]` return hint gives one hint per name, in order; any other
    hint is the one value of a single name.

    Raises:
        TypeError: The class declares no `returns`, or names another number
            of values than forward returns.
    """
    returned = read_return_hint(cls)
    hints = get_args(returned) if get_origin(returned) is tuple else (returned,)
    if not is_chain_module(cls):
        raise TypeError(
            f"{cls.__name__} declares no `returns`, the names of the values its "
            "forward returns"
        )
    if len(hints) != len(cls.returns):
        raise TypeError(
            f"{cls.__name__}.returns names {len(cls.returns)} values; its forward "
            f"returns {len(hints)}"
        )

    returns = {}
    for name, hint in zip(cls.returns, hints):
        returns[name] = hint
    return returns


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
    if get_origin(hint):
        return str(hint)
    return getattr(hint, "__name__", str(hint))


def format_forward(cls: type[nn.Module]) -> str:
    """Format forward by names, as `forward(image) -> pyramid, prefix_tokens`."""
    names = []
    for parameter in read_forward_inputs(cls):
        names.append(parameter.name)
    return f"forward({', '.join(names)}) -> {', '.join(read_returns(cls))}"
