"""List the registered modules and which of them connect."""

from __future__ import annotations

import inspect
from dataclasses import dataclass

import pandas as pd
import torch.nn as nn

from .published import read_published
from .registry import MODULES
from .signature import format_forward, read_forward_inputs, read_return_hints
from .spec import resolve_names


@dataclass(frozen=True)
class ModuleRow:
    """One row of the module table."""

    family: str
    name: str
    cls: str
    inputs: str
    outputs: str
    forward: str
    publishes: str
    requires: str


@dataclass(frozen=True)
class ConnectionRow:
    """One module that can run right before or right after another, and the values between them."""

    position: str
    name: str
    values: str


def list_modules(name: str | None = None) -> pd.DataFrame:
    """List the registered modules, or what connects to one of them.

    Args:
        name: A module's registered name. None lists every module.

    Returns:
        With no name, one row per registered name, indexed by `family`
        (`encoder`, `decoder`, `head`, `monolith`, or `custom` for a class
        registered outside the library) and `name`: its `class`; `inputs`
        and `outputs`, the chain names of the values it reads and writes;
        `forward`, their type hints; `publishes`, what later modules can
        take; and `requires`, the arguments a caller must give.
        With a name, one row per module that can run right `before` or
        `after` it, with the `values` passed between them: the names the
        later module reads that the earlier one writes, with the same hint.

    Examples:
        >>> list_modules().loc[("decoder", "unet"), ["inputs", "outputs"]].tolist()
        ['pyramid', 'feature_map']
        >>> list_modules().loc["head"].index
        Index(['classification', 'regression', 'segmentation'], dtype='object', name='name')
        >>> list_modules("unet")
                                  values
        position name
        before   clay             pyramid
                 dinov3           pyramid
                 ...
        after    regression       feature_map
                 segmentation     feature_map
    """
    if name is None:
        return build_module_table()
    return build_connection_table(name)


def build_module_table() -> pd.DataFrame:
    """Return one row per registered name, grouped by family: its class, forward, publications and requirements."""
    published: set[str] = set()
    for cls in MODULES.values():
        published.update(read_published(cls))

    rows = []
    for family in MODULES.families:
        for name, cls in MODULES.items():
            if MODULES.find_family(cls) != family:
                continue

            read, written = resolve_names(cls, None, None)
            rows.append(
                ModuleRow(
                    family=family,
                    name=name,
                    cls=cls.__name__,
                    inputs=", ".join(read),
                    outputs=", ".join(written),
                    forward=format_forward(cls),
                    publishes=", ".join(read_published(cls)),
                    requires=", ".join(find_required_arguments(cls, published)),
                )
            )

    table = pd.DataFrame(rows).set_index(["family", "name"])
    return table.rename(columns={"cls": "class"})


def build_connection_table(name: str) -> pd.DataFrame:
    """Return the names that can run right before and right after a name, through which values."""
    cls = MODULES[name]
    before = []
    after = []
    for other, other_cls in MODULES.items():
        passed = find_passed_names(other_cls, cls)
        if passed:
            before.append(ConnectionRow("before", other, ", ".join(passed)))

        passed = find_passed_names(cls, other_cls)
        if passed:
            after.append(ConnectionRow("after", other, ", ".join(passed)))

    columns = pd.Index(["position", "name", "values"])
    return pd.DataFrame(before + after, columns=columns).set_index(["position", "name"])


def find_passed_names(previous: type[nn.Module], cls: type[nn.Module]) -> list[str]:
    """Return the names `cls` reads that `previous` writes, each with the same type hint.

    `cls` can run right after `previous` when it reads only values
    `previous` writes, or chain inputs `previous` itself reads, such as the
    image; both by their declared names.

    Returns:
        The names passed, in `cls`'s reading order; none when `cls` reads a
        value `previous` neither writes nor reads, or none it writes.
    """
    previous_read, previous_written = resolve_names(previous, None, None)

    available = {}
    for value_name, parameter in zip(previous_read, read_forward_inputs(previous)):
        available[value_name] = parameter.annotation
    for value_name, hint in zip(previous_written, read_return_hints(previous)):
        available[value_name] = hint

    read, _ = resolve_names(cls, None, None)
    passed = []
    for value_name, parameter in zip(read, read_forward_inputs(cls)):
        if available.get(value_name) != parameter.annotation:
            return []
        if value_name in previous_written:
            passed.append(value_name)

    return passed


def find_required_arguments(cls: type[nn.Module], published: set[str]) -> list[str]:
    """Return the constructor arguments only a caller can give."""
    own = set(read_published(cls))
    required = []
    for argument, parameter in inspect.signature(cls).parameters.items():
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        if parameter.default is not inspect.Parameter.empty:
            continue
        if argument in published and argument not in own:
            continue
        required.append(argument)
    return required
