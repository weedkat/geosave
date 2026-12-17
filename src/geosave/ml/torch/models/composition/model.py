"""Hugging Face releases of native TensorDict sequences."""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self, cast

from huggingface_hub import ModelHubMixin, hf_hub_download
from safetensors.torch import load_model, save_model
from tensordict.nn import TensorDictSequential
from torch.nn.parameter import is_lazy

from geosave.geodata.raster.context.typing import ContextReader
from geosave.typing import NamedRasters
from geosave.utils import warn_main_classes

from .module import Module


class Model(
    TensorDictSequential,
    ModelHubMixin,
    library_name="geosave",
    repo_url="https://github.com/weedkat/geosave",
    docs_url="https://weedkat.github.io/geosave/",
):
    """A TensorDictSequential that can save and reload a GeoSave release.

    Args:
        modules: Named `Module` instances in execution order.
        selected_out_keys: Outputs returned by keyword calls. By default
            the model returns the last module’s outputs. Select intermediate
            keys explicitly to include them in the result.
    """

    def __init__(
        self,
        modules: Mapping[str, Module],
        selected_out_keys: list[str] | None = None,
    ) -> None:
        if not modules:
            raise ValueError("A model needs at least one module")

        for name, module in modules.items():
            if not isinstance(module, Module):
                raise TypeError(
                    f"Expected a Module for {name!r}. Use Module.wrap for a PyTorch network."
                )

        if selected_out_keys is None:
            selected_out_keys = list(modules.values())[-1].out_keys

        super().__init__(
            OrderedDict(modules), selected_out_keys=list(selected_out_keys)
        )

    def __repr__(self) -> str:
        forward = [("Module", "Inputs", "Outputs")]
        construction = [("Module", "Published attributes")]
        for name, step in self.module.named_children():
            module = cast(Module, step)
            network = module if module.operation is None else module.operation.module
            label = f"{name} · {type(network).__name__}"
            inputs = ", ".join(map(str, module.in_keys))
            outputs = ", ".join(map(str, module.out_keys))
            forward.append((label, inputs, outputs))

            for index, (key, value) in enumerate(module._published_values().items()):
                construction.append((label if index == 0 else "", f"{key} = {value!r}"))

        inputs = ", ".join(map(str, self.in_keys))
        outputs = ", ".join(map(str, self.out_keys))
        lines = [f"{type(self).__name__}({inputs}) → {outputs}", "", "Forward"]
        width = max(len(row[0]) for row in forward)
        input_width = max(len(row[1]) for row in forward)
        for label, inputs, outputs in forward:
            lines.append(
                f"    {label:<{width}}    {inputs:<{input_width}}    {outputs}"
            )

        if len(construction) > 1:
            lines.extend(["", "Construction"])
            for label, attributes in construction:
                lines.append(f"    {label:<{width}}    {attributes}")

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
    def pixel_keys(self) -> list[str]:
        """Return the model inputs supplied by rasters in model order."""
        context = self.context
        return [key for key in self.in_keys if key not in context]

    @property
    def context(self) -> dict[str, ContextReader[NamedRasters]]:
        """Readers for context inputs supplied by the dataset or pipeline."""
        readers = {}
        for module in self.module.children():
            readers.update(cast(Module, module).context)

        return {key: readers[key] for key in self.in_keys if key in readers}

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        """Construct the sequence from an ordered model recipe.

        Args:
            config: Named `modules` and optional `selected_out_keys`. Each module
                uses the recipe accepted by `Module.from_config`.
        """
        from .builder import ModelBuilder

        builder = ModelBuilder()
        for name, entry in config["modules"].items():
            try:
                module = Module.from_config(entry, builder=builder)
                builder.add(name, module)
            except Exception as error:
                error.add_note(f"While building module {name!r}")
                raise

        return cls(
            modules=builder.modules, selected_out_keys=config.get("selected_out_keys")
        )

    @property
    def config(self) -> dict[str, Any]:
        """Return the ordered module recipes and selected outputs."""
        return {
            "modules": {
                name: cast(Module, step).to_config()
                for name, step in self.module.named_children()
            },
            "selected_out_keys": list(self.out_keys),
        }

    def _save_pretrained(self, save_directory: Path) -> None:
        """Keep module order in config.json and save the complete sequence."""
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
        **model_kwargs: Any,
    ) -> Self:
        """Rebuild the named sequence and restore its weights."""
        model = cls.from_config(model_kwargs)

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
