"""Build one chain module from its configuration: a class and its constructor arguments.

    {"name": "dinov3", "init_args": {"in_channels": 4}}
        │ ModuleConfig.complete   "dinov3" ──▶ DINOv3, every constructor argument written out
        ▼ ModuleConfig.build      DINOv3(in_channels=4, ...)

Names overwriting those the class declares, `inputs` and `outputs`, belong to
a `ModuleSpec`; `ModelChain.from_config` splits each configuration entry into
the two.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from importlib import import_module
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import nn

from .published import fill_published_arguments
from .registry import MODULES


class ModuleConfig(BaseModel):
    """Select a registered or an importable module class, with its constructor arguments.

    Attributes:
        name: Case-insensitive name in `MODULES`.
        class_path: Importable module and class name. Supply exactly one of
            `name` and `class_path`.
        init_args: Keyword arguments passed to the selected constructor.

    Examples:
        >>> ModuleConfig(name="dinov3", init_args={"in_channels": 4}).find_class()
        <class 'geosave.ml.torch.model.modules.encoder.dinov3.DINOv3'>
    """

    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1)
    class_path: str | None = None
    init_args: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_selector(self) -> Self:
        """Require exactly one construction selector.

        Returns:
            This configuration, without importing or constructing the
            selected class.

        Raises:
            ValueError: Both selectors are given, or neither is.
        """
        if (self.name is None) == (self.class_path is None):
            raise ValueError("Specify exactly one of name or class_path")

        return self

    def find_class(self) -> type[nn.Module]:
        """Return the class this configuration selects.

        Raises:
            KeyError: The name is not registered.
            AttributeError: The imported module has no such class.
        """
        if self.class_path is not None:
            module_name, _, attribute = self.class_path.rpartition(".")
            return getattr(import_module(module_name), attribute)

        # The validator guarantees a name when there is no class path.
        assert self.name is not None
        return MODULES[self.name]

    def complete(
        self,
        upstream: Sequence[Mapping[str, nn.Module]],
        standard_args: Mapping[str, object],
    ) -> ModuleConfig:
        """Return this configuration with every constructor argument written out.

        Args:
            upstream: The modules this one's values come from, nearest first:
                the modules writing what it reads, then the modules writing
                what those read, and so on. Their published values fill
                omitted arguments.
            standard_args: Standard arguments the task knows, such as
                `num_classes`, filling parameters of their name still omitted.

        Returns:
            A copy whose `init_args` hold the explicit arguments, the
            published ones, the standard ones, then the constructor's defaults.

        Raises:
            TypeError: An argument does not fit the constructor, or a
                published value does not fit its parameter.
        """
        cls = self.find_class()
        arguments = fill_published_arguments(cls, upstream, self.init_args)

        parameters = inspect.signature(cls).parameters
        for name, value in standard_args.items():
            if name in parameters and name not in arguments:
                arguments[name] = value

        bound = inspect.signature(cls).bind(**arguments)
        bound.apply_defaults()

        # A module without its own __init__ has nn.Module's (*args, **kwargs);
        # their bound defaults are no arguments of their own.
        init_args = {}
        for name, value in bound.arguments.items():
            kind = bound.signature.parameters[name].kind
            if kind is inspect.Parameter.VAR_KEYWORD:
                init_args.update(value)
            elif kind is not inspect.Parameter.VAR_POSITIONAL:
                init_args[name] = value

        return self.model_copy(update={"init_args": init_args})

    def build(self) -> nn.Module:
        """Construct the selected class with this configuration's arguments."""
        return self.find_class()(**self.init_args)

    def release(self) -> dict[str, Any]:
        """Return this configuration as a release stores it.

        Returns:
            The configuration as JSON values, tuples as lists, with
            `pretrained` off, so loading a release reads its saved weights
            instead of upstream ones.
        """
        init_args = dict(self.init_args)
        if "pretrained" in init_args:
            init_args["pretrained"] = False
        return self.model_copy(update={"init_args": init_args}).model_dump(
            mode="json", exclude_none=True
        )
