"""List the registered modules and which of them connect."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any

import pandas as pd

from .module import Module
from .published import read_published_types
from .registry import (
    CLASSIFICATION,
    DECODER,
    DETECTION,
    ENCODER,
    HEAD,
    REGRESSION,
    SEGMENTATION,
)

_COMPONENTS = {"encoder": ENCODER, "decoder": DECODER, "head": HEAD}


_ARCHITECTURES = {
    "segmentation": SEGMENTATION,
    "regression": REGRESSION,
    "classification": CLASSIFICATION,
    "detection": DETECTION,
}


def list_models() -> pd.DataFrame:
    """List complete architectures available through `gs.create_torch_model`.

    Returns:
        A table indexed by task and architecture with the class path used for release.

    Examples:
        >>> list_models().loc["regression"].index.tolist()
        ['ibm_granite_biomass']
    """
    rows = []
    for task, registry in _ARCHITECTURES.items():
        for name in registry:
            rows.append((task, name, registry.class_path(name)))
    return pd.DataFrame(
        rows, columns=pd.Index(["task", "architecture", "class_path"])
    ).set_index(["task", "architecture"])


def list_encoder_weights(encoder: str | None = None) -> pd.DataFrame:
    """List variant names accepted by `gs.create_torch_model(encoder_weights=...)`.

    Reads registered encoders' `MODEL_SPECS` without building a model or
    downloading weights. A variant can exist without a pretrained checkpoint.

    Args:
        encoder: Registered encoder name. Omit to list all encoders with variants.

    Returns:
        A table indexed by encoder and weights, or by weights alone when
        filtered. The `default` column marks the encoder's constructor default.
        Encoders without named variants return an empty table.

    Raises:
        KeyError: The encoder name is unknown.

    Examples:
        >>> list_encoder_weights("prithvi").index.tolist()
        ['prithvi_eo_v1_100', 'prithvi_eo_v2_300', 'prithvi_eo_v2_600']
    """
    rows = []
    for name in ENCODER if encoder is None else [encoder]:
        cls = ENCODER[name]
        specs = getattr(cls, "MODEL_SPECS", None)
        if not specs:
            continue

        parameter = inspect.signature(cls).parameters.get("weights")
        for weights in specs:
            rows.append(
                (name, weights, parameter is not None and weights == parameter.default)
            )

    table = pd.DataFrame(rows, columns=pd.Index(["encoder", "weights", "default"]))
    if encoder is not None:
        return table.drop(columns="encoder").set_index("weights")
    return table.set_index(["encoder", "weights"])


def list_modules(*, family: str | None = None) -> pd.DataFrame:
    """Browse registered modules by the TensorDict keys they read and write.

    Args:
        family: Filter by `encoder`, `decoder` or `head`.

    Returns:
        A table indexed by family and registered name. The `inputs` column
        lists required keys and `opt_inputs` lists optional keys. Use
        `describe_module` for constructor arguments and possible connections.

    Examples:
        >>> list_modules().loc[("decoder", "unet"), ["inputs", "outputs"]].tolist()
        ['pyramid', 'feature_map']
    """
    registries = _COMPONENTS if family is None else {family: _COMPONENTS[family]}
    rows = []
    for role, registry in registries.items():
        for name, cls in registry.items():
            inputs, outputs = registry.keys_for(name)
            rows.append(
                (
                    role,
                    name,
                    cls.__name__,
                    ", ".join(inputs),
                    ", ".join(cls.opt_in_keys),
                    ", ".join(outputs),
                )
            )

    columns = pd.Index(["family", "name", "class", "inputs", "opt_inputs", "outputs"])
    return pd.DataFrame(rows, columns=columns).set_index(["family", "name"])


@dataclass(frozen=True)
class ModuleInfo:
    """Interface and documentation of a registered module.

    Attributes:
        name: Registered name.
        family: Registry containing the module.
        cls: Python class, available without constructing the module.
        required_args: Constructor parameters without defaults, keyed by name.
        optional_args: Constructor parameters with defaults, keyed by name.
        publishes: Attribute names and types offered to later constructors.
        inputs: Required TensorDict keys for the forward pass.
        opt_inputs: Additional keys that the forward pass accepts when supplied.
        outputs: TensorDict keys written during the forward pass.
        before: Registered names that can supply the input keys.
        after: Registered names that can use the output keys.
    """

    name: str
    family: str
    cls: type[Module]
    required_args: dict[str, inspect.Parameter]
    optional_args: dict[str, inspect.Parameter]
    publishes: dict[str, Any]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    before: tuple[str, ...]
    after: tuple[str, ...]

    @property
    def opt_inputs(self) -> tuple[str, ...]:
        """Optional forward inputs in positional order."""
        return self.cls.opt_in_keys

    def __repr__(self) -> str:
        summary, _, details = inspect.cleandoc(self.cls.__doc__ or "").partition("\n\n")
        lines = [f"{self.cls.__name__} · {self.family} ({self.name})"]
        if summary:
            lines.append(summary)

        lines.extend(["", "Constructor"])
        for label, args in (
            ("Required", self.required_args),
            ("Optional", self.optional_args),
        ):
            if args:
                lines.append(f"    {label}")
            for name, param in args.items():
                annotation = param.annotation
                if annotation is not inspect.Parameter.empty:
                    if not isinstance(annotation, str):
                        annotation = inspect.formatannotation(annotation)
                    name += f": {annotation}"
                if param.default is not inspect.Parameter.empty:
                    name += f" = {param.default!r}"
                lines.append(f"        {name}")

        if not self.required_args and not self.optional_args:
            lines.append("    No named arguments")
        if self.publishes:
            lines.append("    Publishes")
            for name, hint in self.publishes.items():
                lines.append(f"        {name}: {inspect.formatannotation(hint)}")

        lines.extend(
            [
                "",
                "Forward",
                f"    Inputs     {', '.join(self.inputs) or '—'}",
                f"    Optional   {', '.join(self.opt_inputs) or '—'}",
                f"    Outputs    {', '.join(self.outputs) or '—'}",
                "",
                "Connections by key",
                f"    Before     {', '.join(self.before) or '—'}",
                f"    After      {', '.join(self.after) or '—'}",
            ]
        )
        if details:
            lines.extend(["", details])
        return "\n".join(lines)


def describe_module(name: str, *, family: str | None = None) -> ModuleInfo:
    """Inspect a registered module without creating it or loading weights.

    A builder can fill required or optional arguments from matching published
    attributes. Explicit arguments take precedence. Connections match declared
    TensorDict keys only. Check the tensor shapes and types when composing modules.

    Args:
        name: Registered module name, matched case-insensitively.
        family: Select `encoder`, `decoder` or `head` when a name is ambiguous.

    Returns:
        The class, constructor parameters, published attributes, forward keys
        and candidate neighbors. Display the result to read the class docstring.

    Raises:
        KeyError: The family or module is unknown.
        ValueError: Multiple families contain the requested name.

    Examples:
        >>> info = describe_module("unet")
        >>> list(info.required_args)
        ['pyramid_channels', 'pyramid_strides']
        >>> "dense" in info.after
        True
    """
    registries = _COMPONENTS if family is None else {family: _COMPONENTS[family]}
    matches = [role for role, registry in registries.items() if name in registry]
    if not matches:
        raise KeyError(f"Unknown module {name!r}")
    if len(matches) > 1:
        raise ValueError(f"Specify family for ambiguous module {name!r}")

    role = matches[0]
    registry = registries[role]
    cls = registry[name]
    inputs, outputs = registry.keys_for(name)

    required = {}
    optional = {}
    for key, parameter in inspect.signature(cls).parameters.items():
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        if parameter.default is inspect.Parameter.empty:
            required[key] = parameter
        else:
            optional[key] = parameter

    # A step can reuse keys already present in the shared TensorDict.
    # At least one key must come from its immediate predecessor.
    before = []
    after = []
    input_keys = set(inputs)
    output_keys = set(outputs)
    for candidates in _COMPONENTS.values():
        for candidate in candidates:
            reads, writes = candidates.keys_for(candidate)
            if input_keys.intersection(writes) and input_keys.issubset(reads + writes):
                before.append(candidate)
            if output_keys.intersection(reads) and set(reads).issubset(
                inputs + outputs
            ):
                after.append(candidate)

    return ModuleInfo(
        name=name.casefold(),
        family=role,
        cls=cls,
        required_args=required,
        optional_args=optional,
        publishes=read_published_types(cls),
        inputs=inputs,
        outputs=outputs,
        before=tuple(before),
        after=tuple(after),
    )
