"""Encode live pipeline settings and decode typed constructor arguments."""

from copy import deepcopy
from dataclasses import fields, is_dataclass
from datetime import datetime, timedelta
from enum import Enum
from inspect import signature
from pydoc import locate
from typing import Any

from huggingface_hub import ModelHubMixin
from jsonargparse import ArgumentParser
from jsonargparse.typing import register_type

from geosave.geodata.raster.products.base import RasterProduct
from geosave.ml.pipeline.preprocessing.raster.base import RasterStep
from geosave.utils.serialization import find_class_path


def serialize_pipeline_argument(arg: Any) -> Any:
    """Keep plain values and describe components by class path and constructor arguments.

    A component exposes the settings needed to reconstruct it as attributes
    named after its constructor arguments.
    """
    if arg is None or isinstance(arg, bool | int | float | str):
        return arg

    if isinstance(arg, datetime):
        return arg.isoformat()

    if isinstance(arg, timedelta):
        return str(arg)

    if isinstance(arg, Enum):
        return arg.name

    if isinstance(arg, list | tuple):
        return [serialize_pipeline_argument(item) for item in arg]

    if isinstance(arg, dict):
        return {key: serialize_pipeline_argument(value) for key, value in arg.items()}

    if callable(getattr(arg, "to_config", None)):
        arguments = arg.to_config()
        if not isinstance(arguments, dict):
            raise TypeError(
                f"{type(arg).__name__}.to_config() must return a dict of constructor arguments"
            )
        if "class_path" in arguments and "init_args" in arguments:
            return arguments
    elif isinstance(arg, ModelHubMixin) and hasattr(arg, "config"):
        arguments = getattr(arg, "config")
    elif is_dataclass(arg) and not isinstance(
        arg,
        (
            type,
            RasterProduct,
            RasterStep,
        ),
    ):
        return {
            field.name: serialize_pipeline_argument(getattr(arg, field.name))
            for field in fields(arg)
            if field.init
        }
    else:
        arguments = {}
        for name, parameter in signature(type(arg)).parameters.items():
            if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
                continue
            if not hasattr(arg, name):
                raise TypeError(
                    f"{type(arg).__name__} must store constructor argument {name!r} "
                    "as an attribute or return its constructor arguments from to_config()"
                )
            arguments[name] = getattr(arg, name)

    return {
        "class_path": find_class_path(type(arg)),
        "init_args": serialize_pipeline_argument(arguments),
    }


def parse_pipeline_arguments(
    pipeline_class: type,
    arguments: dict[str, Any],
    *,
    skip: set[str | int] | None = None,
) -> dict[str, Any]:
    """Decode typed settings without letting jsonargparse mutate the recipe."""
    parser = ArgumentParser(exit_on_error=False)
    parser.add_class_arguments(pipeline_class, skip=skip)
    settings = parser.parse_object(deepcopy(arguments))
    return vars(parser.instantiate_classes(settings))


def parse_raster_product(recipe: dict[str, Any]) -> RasterProduct:
    """Validate the concrete constructor shared by training and release configs."""
    if not isinstance(recipe, dict) or not isinstance(recipe.get("class_path"), str):
        raise ValueError("A raster product needs a class_path")
    product = locate(recipe["class_path"])
    if not isinstance(product, type) or not issubclass(product, RasterProduct):
        raise TypeError(f"{recipe['class_path']} does not implement load(region)")

    parser = ArgumentParser(exit_on_error=False)
    parser.add_class_arguments(product)
    settings = parser.parse_object(deepcopy(recipe.get("init_args", {})))
    return product(**vars(parser.instantiate_classes(settings)))


# jsonargparse checks protocol method signatures for exact equality. Both
# LightningCLI and releases accept products with extra optional load arguments.
register_type(
    RasterProduct,
    serializer=serialize_pipeline_argument,
    deserializer=parse_raster_product,
    type_check=isinstance,
)
