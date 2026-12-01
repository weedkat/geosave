"""Compose model modules into a graph of named values."""

from __future__ import annotations

import inspect
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Self, get_origin

from huggingface_hub import ModelHubMixin, hf_hub_download
from safetensors.torch import load_model, save_model
from torch import nn

from .config import ModuleConfig
from .signature import (
    format_hint,
    read_forward_inputs,
    read_return_hint,
    read_returns,
)
from .spec import ModuleSpec, resolve_names

# The names a module reads and writes, given or None for its own; by module name.
type Names = Mapping[str, Sequence[str] | None]


class ModelChain(
    nn.Module,
    ModelHubMixin,
    library_name="geosave",
    repo_url="https://github.com/weedkat/geosave",
    docs_url="https://weedkat.github.io/geosave/",
):
    """Run modules in the order written, each reading named values earlier ones wrote.

    Every value has one name in the chain. A module reads its forward
    parameters from values of the names its spec gives, or of its
    parameter names, and writes its returned values under the names its
    spec gives, or its `returns`. A value comes from a chain input or from
    the one earlier module that writes it; names therefore describe a
    graph: two encoders reading `s1` and `s2` are parallel branches, and a
    fusion module reading both joins them. Names and type hints are read
    when the chain is built, so a module assigned later must read and return
    the same as the one it replaces.

    Chain inputs are the values the first module reads, and those a spec
    names in its `inputs` that no module writes. The last module's result is
    the chain's.

    Args:
        **modules: Specs by module name, in calling order.

    Raises:
        TypeError: The modules do not connect; see `check_chain`.

    A chain built with `from_config` saves and loads through the Hugging Face
    Hub mixin: `save_pretrained(folder)`, `push_to_hub(repo)` and
    `from_pretrained(folder_or_repo, revision=...)`.

    Examples:
        >>> chain = ModelChain(
        ...     s1_encoder=ModuleSpec(Prithvi(...), inputs=("s1",), outputs=("s1_pyramid",)),
        ...     s2_encoder=ModuleSpec(Prithvi(...), inputs=("s2",), outputs=("s2_pyramid",)),
        ...     fusion=ModuleSpec(Concat(), inputs=("s1_pyramid", "s2_pyramid")),
        ...     decoder=ModuleSpec(UNet(...)),
        ...     head=ModuleSpec(SegmentationHead(num_classes=9)),
        ... )
        >>> [parameter.name for parameter in chain.inputs]
        ['s1', 's2']
        >>> chain(s1=s1, s2=s2).shape
        torch.Size([2, 9, 224, 224])
    """

    def __init__(self, **modules: ModuleSpec) -> None:
        super().__init__()

        classes = {}
        inputs = {}
        outputs = {}
        for name, spec in modules.items():
            if not isinstance(spec, ModuleSpec):
                raise TypeError(
                    f"{name!r} is not a ModuleSpec; place a built module in the "
                    "chain as ModuleSpec(module, inputs=..., outputs=...)"
                )
            classes[name] = type(spec.module)
            inputs[name] = spec.inputs
            outputs[name] = spec.outputs
        self._inputs = check_chain(classes, inputs, outputs)

        # Names are read once, so forward runs without inspecting and traces under torch.compile.
        self._parameter_names: dict[str, tuple[str, ...]] = {}
        self._input_names: dict[str, tuple[str, ...]] = {}
        self._output_names: dict[str, tuple[str, ...]] = {}
        self._returns_tuple: dict[str, bool] = {}
        for name, spec in modules.items():
            cls = type(spec.module)
            parameters = []
            for parameter in read_forward_inputs(cls):
                parameters.append(parameter.name)
            read, written = resolve_names(cls, spec.inputs, spec.outputs)
            self._parameter_names[name] = tuple(parameters)
            self._input_names[name] = read
            self._output_names[name] = written
            self._returns_tuple[name] = get_origin(read_return_hint(cls)) is tuple
            self.add_module(name, spec.module)

        self._configs: dict[str, ModuleConfig] | None = None

    @classmethod
    def from_config(cls, config: Mapping[str, Mapping[str, Any]]) -> Self:
        """Build a chain from a configuration parsed from JSON or YAML.

        Each entry selects a class by registered `name` or `class_path`, with
        its `init_args`, and may name the values it reads and writes with
        `inputs` and `outputs`. The connections are checked from the selected
        classes before any module is built, so a misconfigured chain fails
        before downloading weights.

        Args:
            config: Module names mapped, in calling order, to their entries.
                Upstream modules supply omitted published arguments.

        Returns:
            The configured chain with its construction recipe.

        Raises:
            ValueError: An entry is invalid.
            TypeError: An argument does not fit, or the modules do not connect.

        Examples:
            >>> ModelChain.from_config({
            ...     "encoder": {"name": "dinov3", "init_args": {"in_channels": 4}},
            ...     "decoder": {"name": "unet"},
            ...     "head": {"name": "segmentation", "init_args": {"num_classes": 2}},
            ... })
        """
        configs: dict[str, ModuleConfig] = {}
        classes: dict[str, type[nn.Module]] = {}
        inputs: dict[str, tuple[str, ...] | None] = {}
        outputs: dict[str, tuple[str, ...] | None] = {}
        for name, entry in config.items():
            # An entry is flat: the class and its arguments, then the names it reads and writes.
            construction = dict(entry)
            given_inputs = construction.pop("inputs", None)
            given_outputs = construction.pop("outputs", None)
            inputs[name] = None if given_inputs is None else tuple(given_inputs)
            outputs[name] = None if given_outputs is None else tuple(given_outputs)
            configs[name] = ModuleConfig.model_validate(construction)
            classes[name] = configs[name].find_class()

        check_chain(classes, inputs, outputs)
        producers = find_producers(classes, inputs, outputs)

        built: dict[str, nn.Module] = {}
        for name, module_config in configs.items():
            upstream = []
            for distance in list_upstream(name, producers):
                modules = {}
                for upstream_name in distance:
                    modules[upstream_name] = built[upstream_name]
                upstream.append(modules)
            try:
                configs[name] = module_config.complete(upstream)
                built[name] = configs[name].build()
            except Exception as error:
                error.add_note(f"While building module {name!r}")
                raise

        specs = {}
        for name, module in built.items():
            specs[name] = ModuleSpec(module, inputs[name], outputs[name])
        chain = cls(**specs)
        chain._configs = configs
        return chain

    @property
    def config(self) -> dict[str, Any]:
        """Return the configuration a release stores.

        Returns:
            Module names mapped to their selector and every constructor
            argument, in calling order, with `pretrained` off; and `inputs`
            and `outputs` where they differ from the class's own names.

        Raises:
            ValueError: The chain was built directly from module specs.
        """
        if self._configs is None:
            raise ValueError(
                "A chain built directly from module specs has no construction "
                "recipe. Use ModelChain.from_config to build a chain for export."
            )

        config = {}
        for name, module_config in self._configs.items():
            entry = module_config.release()
            own_inputs, own_outputs = resolve_names(
                module_config.find_class(), None, None
            )
            if self._input_names[name] != own_inputs:
                entry["inputs"] = list(self._input_names[name])
            if self._output_names[name] != own_outputs:
                entry["outputs"] = list(self._output_names[name])
            config[name] = entry
        return config

    def _save_pretrained(self, save_directory: Path) -> None:
        """Write the configuration as config.json and the weights as model.safetensors."""
        (save_directory / "config.json").write_text(json.dumps(self.config, indent=2))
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
        **modules: Mapping[str, Any],
    ) -> Self:
        """Rebuild the chain from config.json, whose entries arrive as `modules`, and load its weights."""
        chain = cls.from_config(modules)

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

        load_model(chain, weights)
        return chain

    @property
    def inputs(self) -> tuple[inspect.Parameter, ...]:
        """Return the chain's inputs, each named with the type hint its readers declare."""
        return self._inputs

    def forward(self, *args: object, **inputs: object) -> object:
        """Run each module on the named values it reads, recording the values it writes.

        Args:
            *args: The chain's inputs in the order `inputs` lists them.
            **inputs: The chain's inputs by name.

        Returns:
            The last module's result, unchanged.

        Raises:
            TypeError: A chain input is missing.
        """
        values: dict[str, Any] = dict(inputs)
        for parameter, value in zip(self._inputs, args):
            values[parameter.name] = value
        for parameter in self._inputs:
            if parameter.name not in values:
                raise TypeError(f"the chain needs its input {parameter.name!r}")

        result: Any = None
        for name, module in self.named_children():
            arguments = {}
            for parameter, value_name in zip(
                self._parameter_names[name], self._input_names[name]
            ):
                arguments[parameter] = values[value_name]

            result = module(**arguments)
            returned = result if self._returns_tuple[name] else (result,)
            for value_name, value in zip(self._output_names[name], returned):
                values[value_name] = value

        return result

    def __repr__(self) -> str:
        """Summarize the chain's inputs, data flow and PyTorch module tree."""
        inputs = []
        for parameter in self._inputs:
            inputs.append(f"{parameter.name}: {format_hint(parameter.annotation)}")
        lines = [f"inputs: {', '.join(inputs)}", "", "data flow:"]

        for name, module in self.named_children():
            arguments = []
            for parameter, value_name in zip(
                self._parameter_names[name], self._input_names[name]
            ):
                arguments.append(
                    parameter
                    if parameter == value_name
                    else f"{parameter}={value_name}"
                )
            written = ", ".join(self._output_names[name])
            lines.append(
                f"  {name}: {type(module).__name__}({', '.join(arguments)}) -> {written}"
            )

        return "\n".join(lines) + f"\n\n{super().__repr__()}"

    def to_mermaid(self) -> str:
        """Return the data flow as a Mermaid flowchart.

        Each edge carries one named value from the module that writes it, or
        from a chain input, labelled with its name and type.

        Returns:
            Mermaid source, rendered by GitHub, JupyterLab, and the Mermaid CLI.

        Examples:
            >>> print(model.to_mermaid())
            flowchart LR
                input_image(["image: image (batch, band, y, x)"])
                ...
        """
        lines = []
        writers = {}
        hints = {}
        for parameter in self._inputs:
            label = f"{parameter.name}: {format_hint(parameter.annotation)}"
            lines.append(f'input_{parameter.name}(["{label}"])')
            writers[parameter.name] = f"input_{parameter.name}"
            hints[parameter.name] = parameter.annotation

        last_name = None
        for name, module in self.named_children():
            lines.append(f'{name}["{name}: {type(module).__name__}"]')
            for value_name in self._input_names[name]:
                label = f"{value_name}: {format_hint(hints[value_name])}"
                lines.append(f'{writers[value_name]} -->|"{label}"| {name}')

            returned = read_returns(type(module))
            for value_name, hint in zip(self._output_names[name], returned.values()):
                writers[value_name] = name
                hints[value_name] = hint
            last_name = name

        lines.append(f'{last_name} --> result(["result"])')

        return "\n".join(["flowchart LR", *(f"    {line}" for line in lines)])

    def _repr_markdown_(self) -> str:
        """Render the data flow in notebooks that display Mermaid."""
        return f"```mermaid\n{self.to_mermaid()}\n```"


def check_chain(
    classes: Mapping[str, type[nn.Module]], inputs: Names, outputs: Names
) -> tuple[inspect.Parameter, ...]:
    """Check that the modules connect by name and type hint, before any is built.

    A module reads each value from a chain input or from the one earlier
    module writing it, with an equal type hint, and writes values no input
    or other module holds. A name nothing writes is a chain input when the
    first module reads it, or when a module names it in its `inputs`.

    Args:
        classes: Module names mapped to module classes, in calling order.
        inputs: Module names mapped to the names their forward parameters
            read, or None for the parameter names.
        outputs: Module names mapped to the names their returned values are
            written under, or None for their `returns`.

    Returns:
        The chain's inputs, in the order they are first read, each with the
        type hint its readers declare.

    Raises:
        TypeError: The names do not fit a module's signature; a module reads
            a name nothing provides, one a later module writes, or one with
            another type hint; or a name is written twice.
    """
    written_by = {}
    for name, cls in classes.items():
        _, written = resolve_names(cls, inputs[name], outputs[name])
        for value_name in written:
            if value_name in written_by:
                raise TypeError(
                    f"{name!r} writes {value_name}, which {written_by[value_name]!r} "
                    "also writes; give one of them another name in its outputs"
                )
            written_by[value_name] = name

    chain_inputs: dict[str, Any] = {}
    hints: dict[str, Any] = {}
    is_first = True
    for name, cls in classes.items():
        read, written = resolve_names(cls, inputs[name], outputs[name])
        for parameter, value_name in zip(read_forward_inputs(cls), read):
            if value_name in hints:
                if hints[value_name] != parameter.annotation:
                    raise TypeError(
                        f"{name!r} reads {value_name} as "
                        f"{format_hint(parameter.annotation)}; it holds "
                        f"{format_hint(hints[value_name])}"
                    )
                continue
            if written_by.get(value_name) == name:
                raise TypeError(
                    f"{name!r} reads and writes {value_name}; give its output "
                    "another name in its outputs"
                )
            if value_name in written_by:
                raise TypeError(
                    f"{name!r} reads {value_name}, which the later module "
                    f"{written_by[value_name]!r} writes; write modules in the "
                    "order they run"
                )
            if not is_first and inputs[name] is None:
                raise TypeError(
                    f"{name!r} reads {value_name}, which no chain input or earlier "
                    "module provides; name it in the module's inputs to read a "
                    "chain input"
                )
            chain_inputs[value_name] = parameter.annotation
            hints[value_name] = parameter.annotation

        for value_name, hint in zip(written, read_returns(cls).values()):
            if value_name in chain_inputs:
                raise TypeError(
                    f"{name!r} writes {value_name}, which is a chain input; give "
                    "it another name in its outputs"
                )
            hints[value_name] = hint
        is_first = False

    parameters = []
    for value_name, hint in chain_inputs.items():
        parameters.append(
            inspect.Parameter(
                value_name, inspect.Parameter.KEYWORD_ONLY, annotation=hint
            )
        )
    return tuple(parameters)


def find_producers(
    classes: Mapping[str, type[nn.Module]], inputs: Names, outputs: Names
) -> dict[str, tuple[str, ...]]:
    """Return, for each module, the earlier modules writing the values it reads.

    Returns:
        Module names mapped to the modules they read from, in the order of
        their forward parameters; a module reading only chain inputs has none.
    """
    written_by = {}
    producers = {}
    for name, cls in classes.items():
        read, written = resolve_names(cls, inputs[name], outputs[name])
        sources = []
        for value_name in read:
            source = written_by.get(value_name)
            if source is not None and source not in sources:
                sources.append(source)
        producers[name] = tuple(sources)
        for value_name in written:
            written_by[value_name] = name
    return producers


def list_upstream(name: str, producers: Mapping[str, Sequence[str]]) -> list[list[str]]:
    """Return the modules upstream of one, by distance: its producers, then theirs.

    Returns:
        One list of module names per distance, nearest first; each module
        appears once, at its nearest distance.
    """
    distances = []
    seen = {name}
    current = list(producers[name])
    while current:
        distance = []
        for upstream_name in current:
            if upstream_name not in seen:
                seen.add(upstream_name)
                distance.append(upstream_name)
        if not distance:
            break
        distances.append(distance)
        following = []
        for upstream_name in distance:
            following.extend(producers[upstream_name])
        current = following
    return distances
