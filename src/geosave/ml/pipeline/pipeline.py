"""Run a model over a raster tree, built from a region by the ingestors: the stages and their order."""

import copy
import inspect
import sys
import types
import typing
from collections.abc import Collection, Mapping
from enum import Enum
from importlib import import_module
from os import PathLike
from pathlib import Path
from typing import Any, Self

import xarray as xr
import yaml
from huggingface_hub import ModelHubMixin, hf_hub_download
from jsonargparse import ArgumentParser

from upath import UPath

from geosave.geodata.core.region import GeoRegion
from geosave.geodata.io.openers import open_raster_tree
from geosave.geodata.io import storage
from geosave.geodata.io.storage import Location

from .ingestion.base import RasterIngestor
from .prediction.base import Predictor
from .preprocessing.preprocessor import Preprocessor
from .publishing.base import Publisher
from .typing import RasterTree

_CONFIG_FILE = "pipeline.yaml"
# The public namespaces a configuration names GeoSave classes by, so a release
# keeps loading after the modules that define them move.
_PUBLIC_NAMESPACES = ("geosave.ml", "geosave.ml.torch")
_STAGING_STORE = "rasters.zarr"


class Pipeline(ModelHubMixin):
    """Turn a raster tree into one task's prediction with one model, and publish it.

    The pipeline runs its stages in a fixed order. Each stage is identified
    by one thing, and its `__call__` is its contract, typed with the values in
    `geosave.ml.pipeline.typing`:

    - ingestors: the source collections they read, one Dataset each; the
      pipeline places them as the leaves of one `RasterTree`
    - preprocessor: the model inputs it makes; `TemporalSamples`
    - predictor: the task and the ML framework of its model; the
      prediction, `PredictedRaster` for dense tasks; jsonargparse builds no
      subscripted generic, so the pipeline returns it typed `Any`
    - publisher: the product format it writes the prediction in; the
      written files

    Args:
        ingestors: Builders of the source collections' rasters.
        preprocessor: Maker of the model inputs.
        predictor: Maker of the prediction, with the model it runs.
        publisher: Writer of the prediction.
        staging_folder: Folder the ingested tree is staged in, as
            `<staging_folder>/rasters.zarr`; None loads it into memory.

    Raises:
        TypeError: The publisher writes another representation than the
            predictor makes.

    Examples:
        >>> pipeline = Pipeline.from_pretrained("org/landcover-s2")
        >>> classes = pipeline(pipeline.ingest(region))
        >>> files = pipeline.publisher(classes, "s3://bucket/kenya")
        >>> pipeline.push_to_hub("org/landcover-s2")
    """

    def __init__(
        self,
        ingestors: list[RasterIngestor],
        preprocessor: Preprocessor,
        predictor: Predictor,
        publisher: Publisher,
        *,
        staging_folder: Location | None = None,
    ) -> None:
        made = _read_prediction(predictor, Predictor)
        written = _read_prediction(publisher, Publisher)
        if made is not None and written is not None and made != written:
            raise TypeError(
                f"{type(predictor).__name__} makes {_describe(made)}, but "
                f"{type(publisher).__name__} writes {_describe(written)}"
            )

        self.ingestors = ingestors
        self.preprocessor = preprocessor
        self.predictor = predictor
        self.publisher = publisher
        self.staging_folder = staging_folder

    @classmethod
    def from_config(cls, config: Location | Mapping[str, Any], model: Any) -> Self:
        """Build a pipeline from its configuration and the model its predictor runs.

        Each stage is selected by `class_path` with its `init_args`, and every
        value is checked against the constructors' type hints before anything
        is built. The configuration leaves out the model; it is passed to the
        predictor as its `model` argument.

        Args:
            config: The configuration itself, or the location of its YAML file.
            model: The model the predictor runs.

        Returns:
            The pipeline the configuration describes.

        Raises:
            jsonargparse.ArgumentError: A stage or a value does not fit its type.

        Examples:
            >>> model = ModelChain.from_pretrained("org/landcover-s2")
            >>> pipeline = Pipeline.from_config("pipeline.yaml", model)
        """
        if isinstance(config, Mapping):
            stages = config
        else:
            stages = yaml.safe_load(storage.create_upath(config).read_text())

        parser = ArgumentParser(exit_on_error=False)
        parser.add_class_arguments(cls)
        parsed = parser.parse_object(_place_model(stages, model))
        return cls(**parser.instantiate_classes(parsed))

    def to_config(self) -> dict[str, Any]:
        """Return the configuration `from_config` rebuilds this pipeline from.

        Each stage's constructor arguments are read from the attributes of the
        same name, as they are now, so a value changed after construction is
        the one returned. The predictor's model is left out.

        Returns:
            The stages as jsonargparse reads them, each `class_path` with its
            `init_args`.

        Raises:
            AttributeError: An object keeps no attribute for a constructor
                argument: a stage breaking the rule, or a value a config
                cannot hold, such as an array or a function.
            ValueError: A stage's class is defined in `__main__`, such as in a
                notebook, so no other session can import it.
            jsonargparse.ArgumentError: A value does not fit its constructor's
                type hint.

        Examples:
            >>> config = pipeline.to_config()
            >>> Pipeline.from_config(config, pipeline.predictor.model).to_config() == config
            True
        """
        config = {
            "ingestors": _read_constructor_config(self.ingestors),
            "preprocessor": _read_constructor_config(self.preprocessor),
            "predictor": _read_constructor_config(self.predictor, skip={"model"}),
            "publisher": _read_constructor_config(self.publisher),
            "staging_folder": _read_constructor_config(self.staging_folder),
        }

        # Parse it as `from_config` will, so a value no config can hold is
        # refused now rather than when the release is loaded.
        parser = ArgumentParser(exit_on_error=False)
        parser.add_class_arguments(type(self))
        parser.parse_object(_place_model(config, self.predictor.model))
        return config

    def _save_pretrained(self, save_directory: Path) -> None:
        """Write `pipeline.yaml`, then the model's own files beside it."""
        model_class = type(self.predictor.model)
        config = {
            "model": _find_class_path(model_class),
            **self.to_config(),
        }
        text = yaml.safe_dump(config, sort_keys=False)
        (save_directory / _CONFIG_FILE).write_text(text)
        self.predictor.model.save_pretrained(save_directory)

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
        """Load the model with its class's `from_pretrained`, then build the stages around it.

        Keyword arguments `from_pretrained` does not take itself go to the
        model's `from_pretrained`.
        """
        path = Path(model_id) / _CONFIG_FILE
        if not path.is_file():
            path = hf_hub_download(
                model_id,
                _CONFIG_FILE,
                revision=revision,
                cache_dir=cache_dir,
                force_download=force_download,
                local_files_only=local_files_only,
                token=token,
            )
        config = yaml.safe_load(Path(path).read_text())

        module_name, _, class_name = config.pop("model").rpartition(".")
        model_class = getattr(import_module(module_name), class_name)
        model = model_class.from_pretrained(
            model_id,
            revision=revision,
            cache_dir=cache_dir,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
            **model_kwargs,
        )
        return cls.from_config(config, model)

    def __call__(self, raster_tree: RasterTree) -> Any:
        """Return the prediction over a raster tree, one temporal sample after another.

        Args:
            raster_tree: One raster leaf per collection under the root, as
                `ingest` builds it from a region.

        Returns:
            The predictor's prediction over every temporal sample.

        Raises:
            RasterValidationError: The tree is not one level.
            ValueError: The tree has no complete temporal window.
            FileExistsError: A stage's staging folder already holds a run.

        Examples:
            >>> classes = pipeline(pipeline.ingest(region))
            >>> classes.class_id.dims
            ('time', 'y', 'x')
        """
        temporal_samples = self.preprocessor(raster_tree)

        return self.predictor(temporal_samples)

    def ingest(self, region: GeoRegion) -> RasterTree:
        """Build every collection's raster over a region into one tree.

        Each ingestor's Dataset becomes the leaf of its name under the root.
        The tree is loaded into memory, or, given a staging folder, written
        there as Zarr once and reopened lazily, so a region larger than
        memory is read from the providers only once.

        Args:
            region: Place and time span to read.

        Returns:
            One tree with one raster leaf per collection.

        Raises:
            ValueError: Two ingestors share a name.
            FileExistsError: The staging folder already holds a tree.

        Examples:
            >>> raster_tree = pipeline.ingest(region)
            >>> list(raster_tree.children)
            ['s2', 's1']
        """
        children = {}
        for ingestor in self.ingestors:
            if ingestor.name in children:
                raise ValueError(f"two ingestors are named {ingestor.name!r}")
            children[ingestor.name] = xr.DataTree(ingestor(region))
        raster_tree = xr.DataTree(children=children)

        if self.staging_folder is None:
            return raster_tree.compute()
        path = storage.create_upath(self.staging_folder) / _STAGING_STORE
        raster_tree.gs.to_zarr(path)
        return open_raster_tree(path, chunks={})


def _read_prediction(stage: object, base: type) -> Any:
    """Return the representation a stage's class gives `base` as its type argument, or None.

    `SegmentationPredictor` subclasses `Predictor[PredictedRaster]` through
    `DensePredictor`, so it gives `PredictedRaster`.
    """
    for cls in type(stage).__mro__:
        for parent in types.get_original_bases(cls):
            if typing.get_origin(parent) is base:
                return typing.get_args(parent)[0]
    return None


def _describe(representation: Any) -> str:
    """Return the description an `Annotated` representation carries, or its name."""
    metadata = getattr(representation, "__metadata__", ())
    if metadata:
        return f"{metadata[0]!r}"
    return getattr(representation, "__name__", repr(representation))


def _place_model(config: Mapping[str, Any], model: Any) -> dict[str, Any]:
    """Return a copy of a pipeline configuration with the model as the predictor's `model` argument.

    The copy is deep because jsonargparse converts the values it parses in
    place, such as an enum member's name into the member.
    """
    placed = copy.deepcopy(dict(config))
    placed["predictor"].setdefault("init_args", {})["model"] = model
    return placed


def _find_class_path(cls: type) -> str:
    """Return the path a configuration names a class by.

    A GeoSave class is named by the public namespace that exports it, such as
    `geosave.ml.torch.SegmentationPredictor`; any other class, such as a
    workspace step, by the module that defines it. Only namespaces already
    imported are searched, so naming a class loads no ML framework.

    Examples:
        >>> _find_class_path(SegmentationPredictor)
        'geosave.ml.torch.SegmentationPredictor'
    """
    for namespace in _PUBLIC_NAMESPACES:
        module = sys.modules.get(namespace)
        if module is not None and getattr(module, cls.__name__, None) is cls:
            return f"{namespace}.{cls.__name__}"

    return f"{cls.__module__}.{cls.__qualname__}"


def _read_constructor_config(value: Any, skip: Collection[str] = ()) -> Any:
    """Return the configuration jsonargparse rebuilds a value from.

    A plain value is returned as it is, an enum member as its name, a path
    as its text, and a list or dict entry by entry. Any other object is returned as its class
    and its constructor arguments, each read from the attribute of the same
    name:

        {"class_path": "geosave.ml.Composite",
         "init_args": {"freq": "MS", "method": "median", ...}}

    Args:
        value: A stage, or one of its constructor arguments.
        skip: Constructor arguments of `value` to leave out.

    Raises:
        AttributeError: An object keeps no attribute for a constructor argument.
        ValueError: An object's class is defined in `__main__`.
    """
    if isinstance(value, Enum):
        return value.name
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, PathLike | UPath):
        return str(value)
    if isinstance(value, list | tuple):
        items = []
        for item in value:
            items.append(_read_constructor_config(item))
        return items
    if isinstance(value, dict):
        entries = {}
        for key, entry in value.items():
            entries[key] = _read_constructor_config(entry)
        return entries

    cls = type(value)
    if cls.__module__ == "__main__":
        raise ValueError(
            f"{cls.__qualname__} is defined in __main__, so no other session can "
            f"import it; move it into an importable module"
        )

    init_args = {}
    for name, parameter in inspect.signature(cls).parameters.items():
        # `object.__init__` gives a class without its own constructor `*args, **kwargs`.
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        if name in skip:
            continue
        init_args[name] = _read_constructor_config(getattr(value, name))
    return {
        "class_path": _find_class_path(cls),
        "init_args": init_args,
    }
