"""Named TensorDict modules and their reconstruction recipes."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from inspect import signature
from pydoc import locate
from typing import TYPE_CHECKING, Any, ClassVar, Self

from tensordict.nn import TensorDictModule, TensorDictModuleBase, dispatch
from torch import nn

from geosave.geodata.raster.context.typing import ContextReader
from geosave.typing import NamedRasters
from geosave.utils import find_class_path

from .published import read_published_types

if TYPE_CHECKING:
    from .builder import ModelBuilder


class Module(TensorDictModuleBase):
    """Read named tensors from a TensorDict and write results back to it.

    Subclasses implement `forward(self, tensordict)` and return the updated
    TensorDict. Use `Module.wrap` for a network that takes positional tensors.

    Attributes:
        in_keys: Names of the input tensors, such as `["image", "centroid"]`.
        out_keys: Names of the tensors written by this step, such as `["features"]`.
        context: Readers for inputs derived from a raster sample, such as
            `{"centroid": read_centroid}`. Other external inputs supply pixels.
        init_args: Constructor arguments recorded for native subclasses.
        config_overrides: Constructor values used only when serializing a native
            module, such as `{"pretrained": False}` for offline restoration.
        published: Explicit constructor values supplied by a wrapped network
            to later steps. Native subclasses annotate attributes with `Published`.

    Examples:
        >>> import torch
        >>> from tensordict import TensorDict
        >>> class Double(Module):
        ...     in_keys = ["image"]
        ...     out_keys = ["features"]
        ...
        ...     def forward(self, tensordict):
        ...         tensordict["features"] = tensordict["image"] * 2
        ...         return tensordict
        >>> sample = TensorDict({"image": torch.ones(2, 3)}, batch_size=[2])
        >>> Double()(sample)["features"].shape
        torch.Size([2, 3])
    """

    # TensorDict replaces these class lists with properties on first construction.
    in_keys: list[str]  # pyright: ignore[reportIncompatibleMethodOverride]  # ty: ignore[incompatible-property-override]
    out_keys: list[str]  # pyright: ignore[reportIncompatibleMethodOverride]  # ty: ignore[incompatible-property-override]
    context: ClassVar[Mapping[str, ContextReader[NamedRasters]]] = {}
    config_overrides: ClassVar[Mapping[str, Any]] = {}
    init_args: dict[str, Any]
    operation: TensorDictModule | None
    published: dict[str, Any]

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        instance = super().__new__(cls)
        if args:
            kwargs = signature(cls).bind_partial(*args, **kwargs).arguments
        instance.init_args = deepcopy(kwargs)
        instance.published = {}
        instance.operation = None
        return instance

    def _published_values(self) -> dict[str, Any]:
        values = {key: getattr(self, key) for key in read_published_types(type(self))}
        values.update(self.published)
        return values

    @staticmethod
    def wrap(
        module: nn.Module,
        *,
        in_keys: list[str],
        out_keys: list[str],
        published: Mapping[str, Any] | None = None,
    ) -> Module:
        """Connect an initialized PyTorch network to named tensors.

        Args:
            module: Live network to run. To save it, provide constructor
                arguments through its `config` mapping or `to_config()` method.
            in_keys: TensorDict inputs in positional argument order.
            out_keys: TensorDict outputs in return order.
            published: Values for later constructors, such as `{"feature_channels": 32}`.

        Returns:
            A module that shares the original network's parameters.
        """
        step = Module()
        step.in_keys = list(in_keys)
        step.out_keys = list(out_keys)
        step.published = dict(published or {})
        step.operation = TensorDictModule(
            module, list(in_keys), list(out_keys), strict=True
        )
        return step

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict):
        """Run the wrapped network.

        Args:
            tensordict: Batch containing the tensors named by `in_keys`.

        Returns:
            The same TensorDict with the network results stored under `out_keys`.
        """
        if self.operation is None:
            raise NotImplementedError(f"{type(self).__name__} must implement forward()")

        return self.operation(tensordict)

    @staticmethod
    def from_config(
        config: Mapping[str, Any], *, builder: ModelBuilder | None = None
    ) -> Module:
        """Reconstruct one module from its recipe.

        Args:
            config: Importable `class_path` and optional `init_args`. External
                networks also require `in_keys` and `out_keys`.
            builder: Supply omitted arguments from earlier steps in this model.

        Returns:
            An initialized native or wrapped module.
        """
        path = config["class_path"]
        network = locate(path)
        if not isinstance(network, type) or not issubclass(network, nn.Module):
            raise TypeError(f"{path} must be an importable torch.nn.Module class")

        args = config.get("init_args", {})
        if issubclass(network, Module):
            if builder is None:
                return network(**args)
            return builder.instantiate(network, **args)

        return Module.wrap(
            network(**args),
            in_keys=config["in_keys"],
            out_keys=config["out_keys"],
            published=config.get("published"),
        )

    def to_config(self) -> dict[str, Any]:
        """Return a recipe that recreates this module without its learned weights."""
        if self.operation is None:
            return {
                "class_path": find_class_path(type(self)),
                "init_args": deepcopy({**self.init_args, **self.config_overrides}),
            }

        network = self.operation.module
        to_config = getattr(network, "to_config", None)
        args = to_config() if callable(to_config) else getattr(network, "config", None)
        if not isinstance(args, Mapping):
            raise TypeError(
                f"Saving {type(network).__name__} requires constructor arguments from to_config() or config"
            )

        entry = {
            "class_path": find_class_path(type(network)),
            "init_args": deepcopy(dict(args)),
            "in_keys": list(self.in_keys),
            "out_keys": list(self.out_keys),
        }
        if self.published:
            entry["published"] = deepcopy(self.published)
        return entry
