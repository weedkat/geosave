"""Place one built module in a chain under the names it reads and writes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from torch import nn

from .signature import read_forward_inputs, read_returns


@dataclass(frozen=True)
class ModuleSpec:
    """A built module and the chain names of the values it reads and writes.

    Without names, the module reads values named as its forward parameters
    and writes them named as its `returns`. Given names keep the module's
    shape: one per forward parameter, in order, and one per returned value.
    A module naming its inputs may read chain inputs no other module writes,
    such as one encoder per sensor.

    Attributes:
        module: The built module.
        inputs: The chain names its forward parameters read, in order; None
            reads them by parameter name.
        outputs: The chain names its returned values are written under, in
            order; None writes them under its `returns`.

    Raises:
        TypeError: The names do not fit the module's forward signature.

    Examples:
        >>> ModuleSpec(Prithvi(...), inputs=("s1",), outputs=("s1_pyramid",))
        >>> ModuleSpec(UNet(...))   # reads `pyramid`, writes `feature_map`
    """

    module: nn.Module
    inputs: tuple[str, ...] | None = None
    outputs: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        # A configuration gives lists; the spec keeps tuples.
        if self.inputs is not None:
            object.__setattr__(self, "inputs", tuple(self.inputs))
        if self.outputs is not None:
            object.__setattr__(self, "outputs", tuple(self.outputs))
        resolve_names(type(self.module), self.inputs, self.outputs)


def resolve_names(
    cls: type[nn.Module],
    inputs: Sequence[str] | None,
    outputs: Sequence[str] | None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return the chain names a module of `cls` reads and writes, after checking their shape.

    It reads only the class, so a configuration is checked before anything
    is built.

    Args:
        cls: The module's class.
        inputs: The names its forward parameters read, or None for the
            parameter names.
        outputs: The names its returned values take, or None for its `returns`.

    Returns:
        The names read, one per forward parameter, and the names written,
        one per returned value.

    Raises:
        TypeError: The class declares no `returns`, a forward parameter has a
            default, or the names miscount, repeat or are not identifiers.
    """
    parameters = []
    for parameter in read_forward_inputs(cls):
        parameters.append(parameter.name)
    returns = list(read_returns(cls))

    read = tuple(parameters) if inputs is None else tuple(inputs)
    written = tuple(returns) if outputs is None else tuple(outputs)
    check_shape(cls, "inputs", "forward parameters", parameters, read)
    check_shape(cls, "outputs", "returns", returns, written)
    return read, written


def check_shape(
    cls: type[nn.Module],
    field: str,
    described: str,
    own: list[str],
    names: tuple[str, ...],
) -> None:
    """Require one valid, distinct name for each of the class's own values.

    Args:
        cls: The module's class.
        field: The spec field the names come from, `inputs` or `outputs`.
        described: What the class's own names are, for the message.
        own: The class's own names.
        names: The names to check.
    """
    if len(names) != len(own):
        raise TypeError(
            f"{cls.__name__} {described} are ({', '.join(own)}); "
            f"{field} names {len(names)}: {names}"
        )
    for name in names:
        if not name.isidentifier():
            raise TypeError(
                f"{cls.__name__} {field} name {name!r} is not an identifier"
            )
        if names.count(name) > 1:
            raise TypeError(
                f"{cls.__name__} {field} repeat {name!r}; each value has its own name"
            )
