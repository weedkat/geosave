"""Define, save and restore task-specific prediction pipelines."""

import json
from abc import ABC, abstractmethod
from inspect import Parameter, signature
from pathlib import Path
from pydoc import locate
from typing import Any, Protocol, Self

from huggingface_hub import ModelHubMixin

from geosave.utils.serialization import find_class_path, warn_main_classes

from .config import parse_pipeline_arguments, serialize_pipeline_argument
from .typing import PipelineInput, PipelineOutput

_PIPELINE_CARD = """---
{{ card_data }}
---

# GeoSave prediction pipeline

Load the release from its directory or Hugging Face repository ID.

```python
from geosave.ml import AutoPipeline

pipeline = AutoPipeline.from_pretrained(".")
print(pipeline)
```

Call the pipeline with the input fields as keyword arguments.

[Prediction guide]({{ docs_url }}guides/pipeline/) · [Source]({{ repo_url }})
"""


class _TrainingModule(Protocol):
    @property
    def model(self) -> object: ...


class BasePipeline[Input: PipelineInput, Output: PipelineOutput](
    ModelHubMixin,
    ABC,
    library_name="geosave",
    model_card_template=_PIPELINE_CARD,
    repo_url="https://github.com/weedkat/geosave",
    docs_url="https://weedkat.github.io/geosave/",
):
    """Base for a prediction workflow with its own constructor and input schema.

    Declare `input_type` and `output_type` on the concrete pipeline. Expose
    input fields as keyword-only parameters of `__call__` and construct the
    input model there. Keep execution settings separate from the input.
    Constructor arguments define the workflow configuration. This base saves
    only the recipe. Use `TorchPipeline` for one trained GeoSave model or
    implement the Hub persistence hooks for custom assets. Save locally
    with `save_pretrained` or share it with `push_to_hub`. Load trusted
    releases using `AutoPipeline.from_pretrained`.

    Examples:
        >>> from geosave.ml import AutoPipeline
        >>> pipeline = AutoPipeline.from_pretrained("sample-pipeline")
        >>> print(pipeline.input_type.model_fields)
    """

    input_type: type[Input]
    output_type: type[Output]
    _constructor_args: dict[str, Any]

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        instance = super().__new__(cls, *args, **kwargs)
        # Bind before __init__ transforms values. Keep live components by
        # reference so capturing a trained model never copies its weights.
        constructor = signature(cls)
        bound = constructor.bind(*args, **kwargs)
        bound.apply_defaults()
        instance._constructor_args = {
            name: value
            for name, value in bound.arguments.items()
            if constructor.parameters[name].kind
            in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
        }
        return instance

    @property
    def init_args(self) -> dict[str, Any]:
        """Read current settings, retaining constructor values for private fields."""
        return {
            name: getattr(self, name, original)
            for name, original in self._constructor_args.items()
        }

    @abstractmethod
    def __call__(self, *args: Any, **settings: Any) -> Output:
        """Run the concrete workflow and return its prediction."""

    def __repr__(self) -> str:
        if not hasattr(self, "input_type") or not hasattr(self, "output_type"):
            return f"{type(self).__name__}{signature(self)}"
        input_type = self.input_type
        lines = [
            f"{type(self).__name__}({input_type.__name__}) → {self.output_type.__name__}"
        ]
        if input_type.__doc__:
            lines.append(input_type.__doc__.strip())
        for name, field in input_type.model_fields.items():
            lines.append(f"    {name} · {field.description or field.annotation}")
        return "\n".join(lines)

    def to_config(self) -> dict[str, Any]:
        """Describe the workflow and its components without trained weights.

        Returns:
            A recipe containing the public class path and constructor arguments.
        """
        return {
            "class_path": find_class_path(type(self)),
            "init_args": serialize_pipeline_argument(self.init_args),
        }

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Self:
        """Construct a workflow from a trusted recipe without loading saved weights.

        Args:
            config: Class path and constructor arguments from `to_config()`.

        Returns:
            The concrete workflow with newly constructed components.
        """
        pipeline_class = cls._pipeline_class(config)
        return pipeline_class._from_init_args(config["init_args"])

    @classmethod
    def _pipeline_class(cls, config: dict[str, Any]) -> type[Self]:
        pipeline_class = locate(config["class_path"])
        if (
            not isinstance(pipeline_class, type)
            or not issubclass(pipeline_class, cls)
            or pipeline_class is BasePipeline
        ):
            raise TypeError(
                f"The recipe must name an importable subclass of {cls.__name__}."
            )
        return pipeline_class

    @classmethod
    def _from_init_args(cls, arguments: dict[str, Any]) -> Self:
        return cls(**parse_pipeline_arguments(cls, arguments))

    def _save_pretrained(self, save_directory: Path) -> None:
        """Write the current recipe, preserving model module order."""
        config = self.to_config()
        warn_main_classes(config)
        (save_directory / "config.json").write_text(json.dumps(config, indent=2))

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
        **overrides: Any,
    ) -> Self:
        """Dispatch the Hub's downloaded config to the concrete pipeline once."""
        if config is None:
            raise FileNotFoundError(f"Missing config.json for {model_id}")

        pipeline_class = cls._pipeline_class(config)
        # Hub also forwards recipe fields for constructors accepting **kwargs.
        overrides.pop("class_path", None)
        overrides.pop("init_args", None)
        if pipeline_class is cls:
            return cls.from_config(
                config | {"init_args": config["init_args"] | overrides}
            )

        return pipeline_class._from_pretrained(
            model_id=model_id,
            revision=revision,
            cache_dir=cache_dir,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
            config=config,
            **overrides,
        )


class AutoPipeline:
    """Build the pipeline selected by a recipe, a release or a training task.

    Examples:
        >>> pipeline = AutoPipeline.from_pretrained("sample-pipeline")
        >>> fresh = AutoPipeline.from_config(pipeline.to_config())
    """

    @staticmethod
    def from_config(config: dict[str, Any]) -> BasePipeline[Any, Any]:
        """Build the concrete pipeline named in a trusted configuration.

        Args:
            config: A recipe from `pipeline.to_config()` with a `class_path`
                and constructor arguments in `init_args`.

        Returns:
            A new workflow without the release's trained weights.
        """
        return BasePipeline.from_config(config)

    @staticmethod
    def from_pretrained(model_id: str | Path, **kwargs: Any) -> BasePipeline[Any, Any]:
        """Restore the concrete pipeline and its weights from a trusted release.

        Args:
            model_id: Local release directory or Hugging Face Hub repository ID.
            **kwargs: Hub options and overrides for the pipeline constructor.

        Returns:
            The workflow with its saved components and weights.
        """
        return BasePipeline.from_pretrained(model_id, **kwargs)

    @staticmethod
    def from_training(
        module: _TrainingModule, datamodule: Any
    ) -> BasePipeline[Any, Any]:
        """Pair a trained model with the prediction settings of its DataModule.

        Args:
            module: Training module holding the trained `model`.
            datamodule: Task DataModule implementing `create_pipeline(model)`.

        Returns:
            The task pipeline using the live model.

        Raises:
            NotImplementedError: The DataModule does not define a pipeline.
        """
        create_pipeline = getattr(datamodule, "create_pipeline", None)
        if create_pipeline is None:
            raise NotImplementedError(
                f"{type(datamodule).__name__} does not define a prediction pipeline."
            )

        return create_pipeline(module.model)
