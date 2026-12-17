"""Construct model modules in publication order."""

from __future__ import annotations

from copy import deepcopy
from inspect import Parameter, signature
from typing import Any, Self

from .model import Model
from .module import Module


class ModelBuilder:
    """Build one model, supplying published values to later constructors.

    Explicit arguments take precedence, including an explicit `None`.
    For each omitted argument, the last module to publish that name supplies its value.
    """

    def __init__(self) -> None:
        self.modules: dict[str, Module] = {}
        self.published: dict[str, Any] = {}

    def instantiate(self, cls: type[Module], /, **kwargs: Any) -> Module:
        """Pass only declared keywords and let the constructor require missing values."""
        arguments = {}
        for key, parameter in signature(cls).parameters.items():
            if parameter.kind not in (
                Parameter.POSITIONAL_OR_KEYWORD,
                Parameter.KEYWORD_ONLY,
            ):
                continue

            if key in kwargs:
                arguments[key] = kwargs[key]
            elif key in self.published:
                arguments[key] = self.published[key]

        return cls(**deepcopy(arguments))

    def add(self, name: str, module: type[Module] | Module, /, **kwargs: Any) -> Self:
        """Add a native class or an initialized module.

        Args:
            name: Unique name in the model.
            module: A class to construct or an existing step, including one
                created by `Module.wrap`.
            **kwargs: Constructor arguments. Undeclared keys are ignored.

        Returns:
            This builder, ready for the next module.
        """
        if name in self.modules:
            raise ValueError(f"Module {name!r} already exists")

        if isinstance(module, Module):
            if kwargs:
                raise TypeError("An initialized module takes no constructor arguments")
        else:
            module = self.instantiate(module, **kwargs)

        self.modules[name] = module
        self.published.update(module._published_values())

        return self

    def build(self, selected_out_keys: list[str] | None = None) -> Model:
        """Assemble the initialized modules in publication order."""
        return Model(modules=self.modules, selected_out_keys=selected_out_keys)
