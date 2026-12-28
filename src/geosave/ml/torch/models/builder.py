"""Construct GeoSave modules in publication order."""

from __future__ import annotations

from copy import deepcopy
from inspect import Parameter, signature
from typing import Any, Self

from .module import Module


class ModelBuilder:
    """Supply the latest published values to later constructors."""

    def __init__(self) -> None:
        self.modules: dict[str, Module] = {}
        self.published: dict[str, Any] = {}

    def instantiate(self, cls: type[Module], /, **init_args: Any) -> Module:
        """Fill declared keywords from explicit arguments, then published values."""
        available = self.published | init_args
        arguments = {}
        for name, parameter in signature(cls).parameters.items():
            if (
                parameter.kind
                in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
                and name in available
            ):
                arguments[name] = available[name]
        return cls(**deepcopy(arguments))

    def add(
        self, name: str, module: type[Module] | Module, /, **init_args: Any
    ) -> Self:
        """Add a module and publish its values to later constructors.

        Args:
            name: Unique name in this composition.
            module: A GeoSave module class or an initialized instance.
            **init_args: Explicit constructor arguments, including explicit None.

        Returns:
            This builder, ready for the next module.
        """
        if name in self.modules:
            raise ValueError(f"Module {name!r} already exists")
        if isinstance(module, type) and issubclass(module, Module):
            module = self.instantiate(module, **init_args)
        elif not isinstance(module, Module):
            raise TypeError("Expected a GeoSave Module or Module class")
        elif init_args:
            raise TypeError("An initialized module takes no constructor arguments")

        self.modules[name] = module
        self.published.update(module.published)
        return self

    def build(self, selected_out_keys: list[str] | None = None) -> Module:
        """Compose the live modules, returning the last outputs by default."""
        return Module(self.modules, selected_out_keys=selected_out_keys)
