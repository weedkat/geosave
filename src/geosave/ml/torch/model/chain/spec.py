"""Place one built module in a chain under the names it reads and writes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from torch import nn

from .signature import format_forward, read_forward_inputs, read_return_hints


@dataclass(frozen=True)
class ModuleSpec:
    """A built module and the chain names of the values it reads and writes, when they differ from its class's.

    A registered module class declares `inputs`, one chain name per forward
    parameter, and `outputs`, one per returned value: one per member of a
    `tuple[...]` return hint, or one for any other hint. A spec overwrites
    either, such as one encoder per sensor reading `s1` instead of `image`;
    a module naming its inputs may read chain inputs no other module writes.
    `list_modules` shows each registered module's names and forward.

    Attributes:
        module: The built module.
        outputs: The chain names its returned values are written under, in
            order; None keeps its class's `outputs`.
        inputs: The chain names its forward parameters read, in order; None
            keeps its class's `inputs`, or its parameter names for a class
            declaring none.

    Raises:
        TypeError: The names do not fit the module's forward signature, or
            neither the spec nor the class names the outputs.

    Examples:
        >>> ModuleSpec(Unet(...))   # reads `pyramid`, writes `feature_map`
        >>> ModuleSpec(Prithvi(...), inputs=("s1",), outputs=("s1_pyramid", "s1_tokens"))
    """

    module: nn.Module
    outputs: tuple[str, ...] | None = None
    inputs: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        # A configuration gives lists; the spec keeps tuples.
        if self.outputs is not None:
            object.__setattr__(self, "outputs", tuple(self.outputs))
        if self.inputs is not None:
            object.__setattr__(self, "inputs", tuple(self.inputs))
        resolve_names(type(self.module), self.inputs, self.outputs)


def read_declared_names(
    cls: type[nn.Module],
) -> tuple[tuple[str, ...], tuple[str, ...] | None]:
    """Return the chain names a module of `cls` reads and writes when no spec overwrites them.

    Args:
        cls: The module's class.

    Returns:
        Its `inputs`, or its forward parameter names when it declares none;
        and its `outputs`, or None when it declares none.
    """
    declared_inputs = getattr(cls, "inputs", None)
    if declared_inputs is None:
        parameters = []
        for parameter in read_forward_inputs(cls):
            parameters.append(parameter.name)
        declared_inputs = parameters

    declared_outputs = getattr(cls, "outputs", None)

    return (
        tuple(declared_inputs),
        None if declared_outputs is None else tuple(declared_outputs),
    )


def resolve_names(
    cls: type[nn.Module],
    inputs: Sequence[str] | None,
    outputs: Sequence[str] | None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Check and return the chain names a module of `cls` reads and writes.

    It reads only the class, so a configuration is checked before anything
    is built.

    Args:
        cls: The module's class.
        inputs: The names its forward parameters read, or None for its
            declared names.
        outputs: The names its returned values take, or None for its
            declared names.

    Returns:
        The names read, one per forward parameter, and the names written,
        one per returned value.

    Raises:
        TypeError: A forward parameter has a default; the names miscount,
            repeat or are not identifiers; or nothing names the outputs.
    """
    declared_inputs, declared_outputs = read_declared_names(cls)

    read = declared_inputs if inputs is None else tuple(inputs)
    written = declared_outputs if outputs is None else tuple(outputs)
    if written is None:
        raise TypeError(
            f"{cls.__name__} declares no outputs; name one per value "
            f"{format_forward(cls)} returns in its spec or configuration"
        )

    check_names(cls, "inputs", len(read_forward_inputs(cls)), read)
    check_names(cls, "outputs", len(read_return_hints(cls)), written)

    return read, written


def check_names(
    cls: type[nn.Module], field: str, count: int, names: tuple[str, ...]
) -> None:
    """Require one valid, distinct name for each value forward reads or returns.

    Args:
        cls: The module's class.
        field: The spec field the names come from, `inputs` or `outputs`.
        count: How many values forward reads or returns.
        names: The names to check.
    """
    if len(names) != count:
        raise TypeError(
            f"{cls.__name__}.{format_forward(cls)}: {field} needs {count} "
            f"name(s), got {len(names)}: {names}"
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
