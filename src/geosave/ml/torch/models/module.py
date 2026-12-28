"""PyTorch modules with named connections and portable recipes."""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Mapping
from copy import deepcopy
from inspect import signature
from pathlib import Path
from pydoc import locate
from typing import Any, ClassVar, Self, cast

from huggingface_hub import ModelHubMixin, hf_hub_download
from safetensors.torch import load_model, save_model
from tensordict import NestedKey, TensorDictBase
from tensordict.nn import TensorDictModule, TensorDictSequential
from torch import nn
from torch.nn.parameter import is_lazy

from geosave.geodata.raster.torch.geotensor import GeoTensor
from geosave.utils.serialization import find_class_path, warn_main_classes

from .published import read_published_types


class Module(
    nn.Module,
    ModelHubMixin,
    library_name="geosave",
    repo_url="https://github.com/weedkat/geosave",
    docs_url="https://weedkat.github.io/geosave/",
):
    """A PyTorch module with named inputs, outputs and a release recipe.

    Subclasses implement an ordinary PyTorch `forward`. Declare `in_keys` in
    argument order, followed by any `opt_in_keys` whose default is None.
    Return a value or tuple in `out_keys` order. During composition TensorDict
    routes these values between children. External PyTorch networks receive
    the data tensor of each GeoTensor. Native children retain the full GeoTensor.

    Args:
        network: An initialized PyTorch network or an ordered mapping of
            GeoSave modules. Custom subclasses call `super().__init__()`.
        in_keys: Positional input names for an external network.
        out_keys: Output names for an external network.
        selected_out_keys: Composed outputs to return in order. Defaults
            to the final child's outputs.
        init_args: Constructor arguments for releasing an external network.
            Pass an empty dictionary for a parameterless constructor.

    Examples:
        >>> import torch
        >>> class Double(Module):
        ...     in_keys = ["features"]
        ...     out_keys = ["doubled"]
        ...
        ...     def forward(self, features):
        ...         return features * 2
        >>> model = Module({"scale": Double()})
        >>> model(features=torch.ones(2, 3)).shape
        torch.Size([2, 3])
    """

    in_keys: list[str]
    opt_in_keys: tuple[str, ...] = ()
    out_keys: list[str]
    config_overrides: ClassVar[Mapping[str, Any]] = {}
    init_args: dict[str, Any] | None
    operation: TensorDictModule | None

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        instance = super().__new__(cls)
        # Only subclass arguments describe a constructor. Direct construction
        # receives live networks whose weights must never be copied here.
        if cls is not Module:
            bound = signature(cls).bind_partial(*args, **kwargs)
            instance.init_args = deepcopy(bound.arguments)
        return instance

    def __init__(
        self,
        network: nn.Module | Mapping[str, Module] | None = None,
        *,
        in_keys: list[str] | None = None,
        out_keys: list[str] | None = None,
        selected_out_keys: list[str] | None = None,
        init_args: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.operation = None
        if network is None:
            if self.opt_in_keys:
                self.in_keys = [*self.in_keys, *self.opt_in_keys]
            return

        if isinstance(network, nn.Module):
            if isinstance(network, Module):
                raise TypeError("Add GeoSave modules directly to a composition")
            if in_keys is None or out_keys is None:
                raise TypeError("A PyTorch network requires in_keys and out_keys")
            self.in_keys = list(in_keys)
            self.out_keys = list(out_keys)
            self.init_args = None if init_args is None else deepcopy(dict(init_args))
            self.operation = TensorDictModule(
                network, [*self.in_keys], [*self.out_keys], strict=True
            )
            return

        if not network:
            raise ValueError("A composition needs at least one module")

        operations = OrderedDict()
        produced = set()
        required = set()
        for name, child in network.items():
            if not isinstance(child, Module):
                raise TypeError(f"{name!r} must be a GeoSave Module")
            required.update(
                key for key in child.required_in_keys if key not in produced
            )
            produced.update(child.out_keys)
            # A nested operation needs named arguments so that a GeoTensor or
            # feature pyramid is passed as a value, not the entire container.
            inputs: list[NestedKey] | dict[str, str] = (
                [*child.in_keys]
                if child.operation is None
                else {key: key for key in child.in_keys}
            )
            operations[name] = TensorDictModule(
                child, inputs, [*child.out_keys], strict=not child.opt_in_keys
            )

        if selected_out_keys is None:
            selected_out_keys = list(next(reversed(operations.values())).out_keys)
        self.operation = TensorDictSequential(
            operations, selected_out_keys=[*selected_out_keys]
        )
        self.in_keys = list(self.operation.in_keys)
        self.opt_in_keys = tuple(key for key in self.in_keys if key not in required)
        self.out_keys = list(selected_out_keys)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Execute the supplied network or sequence. Subclasses override this method."""
        if self.operation is None:
            raise NotImplementedError(f"{type(self).__name__} must implement forward")
        if isinstance(self.operation, TensorDictSequential):
            return self.operation(*args, **kwargs)

        # Leave the original raster available to other children in the batch.
        if args and isinstance(args[0], TensorDictBase):
            batch = args[0]
            inputs = batch.select(*self.in_keys)
            for key in self.in_keys:
                if isinstance(image := inputs[key], GeoTensor):
                    inputs[key] = image.tensor
            kwargs.setdefault("tensordict_out", batch)
            return self.operation(inputs, *args[1:], **kwargs)

        args = tuple(x.tensor if isinstance(x, GeoTensor) else x for x in args)
        for key, value in kwargs.items():
            if isinstance(value, GeoTensor):
                kwargs[key] = value.tensor
        return self.operation(*args, **kwargs)

    @property
    def required_in_keys(self) -> list[str]:
        """External inputs that must be supplied by the caller."""
        return [key for key in self.in_keys if key not in self.opt_in_keys]

    @property
    def components(self) -> dict[str, Module]:
        """Live child modules in execution order for a composition."""
        if not isinstance(self.operation, TensorDictSequential):
            return {}
        return {
            name: cast(Module, step.module)
            for name, step in self.operation.module.named_children()
        }

    def __getitem__(self, name: str) -> Module:
        return self.components[name]

    @property
    def published(self) -> dict[str, Any]:
        """Constructor values exposed to subsequent modules, latest first in priority."""
        if isinstance(self.operation, TensorDictSequential):
            values = {}
            for child in self.components.values():
                values.update(child.published)
            return values

        network = self if self.operation is None else self.operation.module
        return {
            name: getattr(network, name) for name in read_published_types(type(network))
        }

    def to_config(self) -> dict[str, Any]:
        """Return the resolved constructor recipe without learned weights."""
        if isinstance(self.operation, TensorDictSequential):
            return {
                "modules": {
                    name: child.to_config() for name, child in self.components.items()
                },
                "selected_out_keys": list(self.out_keys),
            }
        if self.operation is not None:
            if self.init_args is None:
                raise TypeError(
                    "Saving an external network requires explicit init_args"
                )
            return {
                "class_path": find_class_path(type(self.operation.module)),
                "init_args": deepcopy(self.init_args),
                "in_keys": list(self.in_keys),
                "out_keys": list(self.out_keys),
            }
        return {
            "class_path": find_class_path(type(self)),
            "init_args": deepcopy({**(self.init_args or {}), **self.config_overrides}),
        }

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        """Reconstruct a module from a trusted, fully resolved recipe.

        Args:
            config: A constructor or ordered composition from `to_config()`.
        """
        if "modules" in config:
            children = {
                name: Module.from_config(recipe)
                for name, recipe in config["modules"].items()
            }
            return cls(children, selected_out_keys=config.get("selected_out_keys"))

        path = config["class_path"]
        network = locate(path)
        if not isinstance(network, type) or not issubclass(network, nn.Module):
            raise TypeError(f"{path} must be an importable PyTorch module class")
        args = deepcopy(config.get("init_args", {}))
        if issubclass(network, cls):
            return network(**args)
        return cls(
            network(**args),
            in_keys=config["in_keys"],
            out_keys=config["out_keys"],
            init_args=args,
        )

    def __repr__(self) -> str:
        if not isinstance(self.operation, TensorDictSequential):
            return super().__repr__()
        inputs = ", ".join(self.in_keys)
        outputs = ", ".join(map(str, self.out_keys))
        lines = [f"{type(self).__name__}({inputs}) → {outputs}", "", "Forward"]
        published = []
        for name, network in self.components.items():
            label = f"{name} · {type(network).__name__}"
            inputs = ", ".join(map(str, network.in_keys))
            outputs = ", ".join(map(str, network.out_keys))
            lines.append(f"    {label}({inputs}) → {outputs}")
            for key, value in network.published.items():
                published.append(f"    {label} · {key} = {value!r}")

        if published:
            lines.extend(["", "Construction", *published])

        total = trainable = 0
        for parameter in self.parameters():
            if is_lazy(parameter):
                lines.extend(["", "Parameters  (uninitialized)"])
                break
            total += parameter.numel()
            if parameter.requires_grad:
                trainable += parameter.numel()
        else:
            lines.extend(
                ["", f"Parameters    {total:,} total    {trainable:,} trainable"]
            )
        return "\n".join(lines)

    @property
    def config(self) -> dict[str, Any]:
        """The live network recipe without weights."""
        return self.to_config()

    def _save_pretrained(self, save_directory: Path) -> None:
        """Keep recipe order in config.json and save all weights."""
        config = self.config
        warn_main_classes(config)
        (save_directory / "config.json").write_text(json.dumps(config, indent=2))
        save_model(self, str(save_directory / "model.safetensors"))

    @classmethod
    def _from_pretrained(
        cls,
        *,
        model_id: str,
        revision: str | None,
        cache_dir: str | Path | None,
        force_download: bool,
        local_files_only: bool,
        token: str | bool | None,
        config: dict[str, Any] | None = None,
        **model_kwargs: Any,
    ) -> Self:
        """Rebuild the network and restore its weights."""
        if config is None:
            raise FileNotFoundError(f"Missing config.json for {model_id}")

        model = cls.from_config({**config, **model_kwargs})

        weights = Path(model_id) / "model.safetensors"
        if not weights.is_file():
            weights = hf_hub_download(
                model_id,
                "model.safetensors",
                revision=revision,
                cache_dir=cache_dir,
                force_download=force_download,
                local_files_only=local_files_only,
                token=token,
            )

        load_model(model, weights, strict=True)
        return model
