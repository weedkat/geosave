"""Define, save and restore task-specific prediction pipelines."""

import json
from abc import ABC, abstractmethod
from inspect import Parameter, signature
from pathlib import Path
from pydoc import locate
from tempfile import TemporaryDirectory
from typing import Any, Protocol, Self, cast

from huggingface_hub import ModelHubMixin, snapshot_download

from geosave.utils import find_class_path, warn_main_classes

from .typing import PipelineInput, PipelineOutput
from .utils import load_stages, serialize_pipeline_argument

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

Call the pipeline with an input object or its fields as keywords.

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

    Implement `__call__` with the signature your workflow needs. Use
    `dispatch` for a typed input with equivalent keyword fields.
    Constructor arguments define the workflow configuration. Save a release locally
    with `save_pretrained` or share it with `push_to_hub`. Load trusted
    releases using `AutoPipeline.from_pretrained`.

    Examples:
        >>> from geosave.ml import AutoPipeline
        >>> pipeline = AutoPipeline.from_pretrained("sample-pipeline")
        >>> print(pipeline.input_type.model_fields)
    """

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
    def __call__(self, *args: Input, **settings: Any) -> Output:
        """Run the concrete workflow and return its prediction."""

    @property
    def input_type(self) -> type[Input]:
        """Pydantic input class declared by the dispatched method."""
        return next(iter(signature(self).parameters.values())).annotation

    @property
    def output_type(self) -> type[Output]:
        """Task output class declared by the dispatched method."""
        return signature(self).return_annotation

    def __repr__(self) -> str:
        if not hasattr(self.__call__, "__signature__"):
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
        # The Hub loader can enter through the abstract base without a task class.
        if cls is BasePipeline:
            return cast(Self, AutoPipeline.from_config(config))

        pipeline_class = locate(config["class_path"])
        if not isinstance(pipeline_class, type) or not issubclass(pipeline_class, cls):
            raise TypeError(f"The recipe must name a subclass of {cls.__name__}.")
        if pipeline_class is not cls:
            return pipeline_class.from_config(config)

        # jsonargparse decodes typed stages and scalar settings. Models and
        # nested workflows construct themselves from their own recipes.
        parameters = signature(cls).parameters
        stages = {}
        components = {}

        def restore(value: Any) -> Any:
            if isinstance(value, list):
                return [restore(item) for item in value]
            if not isinstance(value, dict):
                return value
            if "class_path" not in value:
                return {key: restore(item) for key, item in value.items()}

            component = locate(value["class_path"])
            if not isinstance(component, type):
                raise TypeError(f"Cannot resolve component {value['class_path']!r}")
            if issubclass(component, BasePipeline):
                return component.from_config(value)
            if hasattr(component, "from_config"):
                return component.from_config(value["init_args"])
            return component(**load_stages(component, value["init_args"], skip=set()))

        for name, value in config["init_args"].items():
            if parameters[name].annotation is Parameter.empty or _contains_component(
                value
            ):
                components[name] = restore(value)
            else:
                stages[name] = value

        arguments = load_stages(cls, stages, skip=set(components))
        return cls(**arguments, **components)

    def _save_pretrained(self, save_directory: Path) -> None:
        """Save the recipe and each component's own trained weights."""
        config = self.to_config()
        warn_main_classes(config)
        arguments = config["init_args"]
        # A nested pipeline or additional model owns its own release directory.
        index = 0

        def save_components(value: Any, recipe: Any) -> None:
            nonlocal index
            if isinstance(value, ModelHubMixin):
                value.save_pretrained(save_directory / f"component_{index}")
                recipe["component_index"] = index
                index += 1
            elif isinstance(value, (list, tuple)):
                for item, entry in zip(value, recipe, strict=True):
                    save_components(item, entry)
            elif isinstance(value, dict):
                for key, item in value.items():
                    save_components(item, recipe[key])

        settings = self.init_args
        for name, value in settings.items():
            if name != "model" or isinstance(value, BasePipeline):
                save_components(value, arguments[name])

        model = settings.get("model")
        if model is None or isinstance(model, BasePipeline):
            (save_directory / "config.json").write_text(json.dumps(config, indent=2))
            return
        if not isinstance(model, ModelHubMixin):
            raise TypeError(
                f"Saving {type(model).__name__} requires a ModelHubMixin. "
                "Use a GeoSave task factory or ModelBuilder for a releasable PyTorch model."
            )

        with TemporaryDirectory(dir=save_directory) as directory:
            folder = Path(directory)
            model.save_pretrained(folder)
            config_path = folder / "config.json"
            model_args = (
                json.loads(config_path.read_text()) if config_path.exists() else {}
            )
            for asset in folder.iterdir():
                if asset.name not in {"config.json", "README.md"}:
                    asset.replace(save_directory / asset.name)

        arguments["model"]["init_args"] = model_args
        # The Hub's default JSON writer sorts keys, changing Model execution order.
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
        config: dict[str, Any],
        **overrides: Any,
    ) -> Self:
        """Restore the model and stages from the same release."""
        folder = Path(model_id)
        if not folder.is_dir():
            folder = Path(
                snapshot_download(
                    model_id,
                    revision=revision,
                    cache_dir=cache_dir,
                    force_download=force_download,
                    local_files_only=local_files_only,
                    token=token,
                )
            )

        # Earlier releases stored the constructor fields beside class_path.
        recipe = dict(config)
        path = recipe.pop("class_path")
        # The Hub mixin also passes the recipe fields as keywords for variadic constructors.
        overrides.pop("class_path", None)
        overrides.pop("init_args", None)
        arguments = {**recipe.get("init_args", recipe), **overrides}
        for name, value in arguments.items():
            arguments[name] = _load_components(value, folder)

        config = {"class_path": path, "init_args": arguments}
        model_config = arguments.get("model")
        if not isinstance(model_config, dict):
            return cls.from_config(config)

        model_class = locate(model_config["class_path"])
        if not isinstance(model_class, type) or not issubclass(
            model_class, ModelHubMixin
        ):
            raise TypeError(
                "the released model must be an importable ModelHubMixin class"
            )
        # Give the model its own config for Hub decoding without modifying the
        # release or duplicating weights in the Hub cache.
        with TemporaryDirectory() as directory:
            model_folder = Path(directory)
            (model_folder / "config.json").write_text(
                json.dumps(model_config["init_args"])
            )
            for asset in folder.iterdir():
                if asset.name not in {"config.json", "README.md"}:
                    (model_folder / asset.name).symlink_to(
                        asset.absolute(), target_is_directory=asset.is_dir()
                    )
            model = model_class.from_pretrained(model_folder, local_files_only=True)

        arguments["model"] = model
        return cls.from_config(config)


def _contains_component(value: Any) -> bool:
    """Identify arguments that require a component's own reconstruction logic."""
    if isinstance(value, ModelHubMixin):
        return True
    if isinstance(value, list):
        return any(_contains_component(item) for item in value)
    if isinstance(value, dict):
        if "class_path" in value:
            return hasattr(locate(value["class_path"]), "from_config")
        return any(_contains_component(item) for item in value.values())
    return False


def _load_components(value: Any, folder: Path) -> Any:
    """Restore nested releases before decoding the remaining configuration."""
    if isinstance(value, list):
        return [_load_components(item, folder) for item in value]
    if not isinstance(value, dict):
        return value
    if "component_index" not in value or "class_path" not in value:
        return {key: _load_components(item, folder) for key, item in value.items()}

    component = locate(value["class_path"])
    index = value["component_index"]
    if (
        not isinstance(component, type)
        or not issubclass(component, ModelHubMixin)
        or type(index) is not int
    ):
        raise TypeError("Expected an importable Hub component and its release index.")
    return component.from_pretrained(
        folder / f"component_{index}", local_files_only=True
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
        pipeline_class = locate(config["class_path"])
        if (
            not isinstance(pipeline_class, type)
            or not issubclass(pipeline_class, BasePipeline)
            or pipeline_class is BasePipeline
        ):
            raise TypeError("The recipe must name an importable pipeline subclass.")
        return pipeline_class.from_config(config)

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
