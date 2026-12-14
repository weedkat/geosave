"""Name the module classes a chain configuration selects.

Library modules register into `MODULES` where they are defined;
`ModuleConfig.find_class` looks a configuration's `name` up here. A
module's name in the chain is free; the registered `name` alone selects the
class. A registered class declares the chain names of the values its forward
reads, `inputs`, and returns, `outputs`, so a configuration names them only to
overwrite them.
"""

from __future__ import annotations

import pkgutil
from collections.abc import Callable, Iterator, Mapping
from importlib import import_module

from torch import nn

from .spec import resolve_names


class Registry(Mapping[str, type[nn.Module]]):
    """Module classes by case-insensitive name.

    The registry reads as a mapping of lower-case names to classes.
    Registration happens when a module defining a class is imported, so the
    registry imports `imports` before its first lookup: a release names
    `dinov3` before anything has imported the module that defines it.

    Args:
        imports: Modules whose `register` decorators fill this registry with
            the library's own classes.

    Examples:
        >>> registry = Registry()
        >>> @registry.register("tiny")
        ... class Tiny(nn.Module):
        ...     inputs = ("image",)
        ...     outputs = ("feature_map",)
        ...     def forward(self, image: Image) -> FeatureMap: ...
        >>> registry["TINY"]
        <class 'Tiny'>
    """

    def __init__(self, imports: tuple[str, ...] = ()) -> None:
        self.imports = imports
        self._classes: dict[str, type[nn.Module]] = {}

    def __getitem__(self, name: str) -> type[nn.Module]:
        self._import_modules()
        try:
            return self._classes[name.casefold()]
        except KeyError:
            raise KeyError(
                f"Unknown name {name!r}; available: {list(self._classes)}"
            ) from None

    def __iter__(self) -> Iterator[str]:
        self._import_modules()
        return iter(self._classes)

    def __len__(self) -> int:
        self._import_modules()
        return len(self._classes)

    @property
    def families(self) -> tuple[str, ...]:
        """Return the family names in `imports` order, then `custom`."""
        names = []
        for package in self.imports:
            names.append(package.rpartition(".")[2])
        names.append("custom")
        return tuple(names)

    def find_family(self, cls: type[nn.Module]) -> str:
        """Return the family of a registered class.

        The family is the last part of the `imports` package that defines the
        class, such as `encoder` for `geosave.ml.torch.model.modules.encoder`. A
        class defined anywhere else is `custom`.
        """
        for package in self.imports:
            if cls.__module__ == package or cls.__module__.startswith(package + "."):
                return package.rpartition(".")[2]
        return "custom"

    def _import_modules(self) -> None:
        """Import each of `imports`, and every module of those that are packages.

        Importing a module runs its `register` decorators.
        """
        for name in self.imports:
            module = import_module(name)
            if not hasattr(module, "__path__"):
                continue

            for submodule in pkgutil.iter_modules(module.__path__):
                import_module(f"{name}.{submodule.name}")

    def register[C: type[nn.Module]](self, name: str) -> Callable[[C], C]:
        """Register a class under a name.

        Args:
            name: Case-insensitive name used in configurations and releases.

        Returns:
            Decorator that registers and returns the class unchanged.

        Raises:
            TypeError: Another class holds the name, or the class does not
                declare one name per forward parameter in `inputs` and one
                per returned value in `outputs`.
        """

        def decorator(cls: C) -> C:
            for attribute in ("inputs", "outputs"):
                if getattr(cls, attribute, None) is None:
                    raise TypeError(
                        f"{cls.__name__} declares no {attribute}; a registered "
                        "module names the values its forward reads and returns"
                    )
            resolve_names(cls, None, None)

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

            self._classes[key] = cls
            return cls

        return decorator


MODULES = Registry(
    imports=(
        "geosave.ml.torch.model.modules.encoder",
        "geosave.ml.torch.model.modules.decoder",
        "geosave.ml.torch.model.modules.head",
        "geosave.ml.torch.model.modules.monolith",
    )
)
