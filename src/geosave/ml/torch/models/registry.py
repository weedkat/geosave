"""Register PyTorch components by role and complete networks by family."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import Any

from geosave.utils import find_class_path

from .composition.module import Module


class Registry(Mapping[str, type[Module]]):
    """Map short names to classes within one role or prediction task.

    Args:
        role: Name used when reporting an unknown component.

    Examples:
        >>> @ENCODER.register("tiny")
        ... class Tiny(Module):
        ...     in_keys = ["image"]
        ...     out_keys = ["pyramid"]
        ...     def forward(self, tensordict): ...
        >>> ENCODER["tiny"] is Tiny
        True
    """

    def __init__(self, role: str = "module") -> None:
        self.role = role
        self._classes: dict[str, type[Module]] = {}
        self._keys: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}

    def keys_for(self, name: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Return the registered input and output names without building the module."""
        return self._keys[name.casefold()]

    def __getitem__(self, name: str) -> type[Module]:
        try:
            return self._classes[name.casefold()]
        except KeyError:
            raise KeyError(
                f"Unknown {self.role} {name!r}. Available: {sorted(self)}"
            ) from None

    def __iter__(self) -> Iterator[str]:
        return iter(self._classes)

    def __len__(self) -> int:
        return len(self._classes)

    def class_path(self, name: str) -> str:
        """Return the public import path of a registered class for a model configuration."""
        return find_class_path(self[name])

    def config(self, name: str, /, **init_args: Any) -> dict[str, Any]:
        """Describe a registered module for Model.from_config.

        Args:
            name: Registered name, matched case-insensitively.
            **init_args: Constructor arguments for the selected module.

        Returns:
            The public class path and arguments, ready for a model configuration.
        """
        return {"class_path": self.class_path(name), "init_args": init_args}

    def register[C: type[Module]](self, name: str) -> Callable[[C], C]:
        """Register a class under a name.

        Args:
            name: Case-insensitive short name used by the model builder.

        Returns:
            Decorator that registers and returns the class unchanged.

        Raises:
            TypeError: Another class holds the name.
        """

        def decorator(cls: C) -> C:
            key = name.casefold()
            known = self._classes.get(key)

            # A notebook cell run again defines a new class under the same path.
            if known is not None and (known.__module__, known.__qualname__) != (
                cls.__module__,
                cls.__qualname__,
            ):
                raise TypeError(
                    f"{name!r} is already registered to {known.__qualname__}"
                )

            # TensorDict converts class lists to properties on first use.
            inputs, outputs = cls.in_keys, cls.out_keys
            if isinstance(inputs, property):
                inputs = inputs.__get__(cls)
            if isinstance(outputs, property):
                outputs = outputs.__get__(cls)

            self._keys[key] = tuple(inputs), tuple(outputs)
            self._classes[key] = cls
            return cls

        return decorator


ENCODER = Registry("encoder")
DECODER = Registry("decoder")
HEAD = Registry("head")

SEGMENTATION = Registry("segmentation architecture")
REGRESSION = Registry("regression architecture")
CLASSIFICATION = Registry("classification architecture")
DETECTION = Registry("detection architecture")
