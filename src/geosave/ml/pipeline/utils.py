"""Dispatch pipeline inputs and serialize or restore release components."""

from collections.abc import Callable
from dataclasses import fields, is_dataclass
from datetime import datetime, timedelta
from enum import Enum
from functools import wraps
from inspect import Parameter, signature
from typing import Any

from huggingface_hub import ModelHubMixin
from jsonargparse import ArgumentParser

from geosave.geodata.products.base import RasterProduct
from geosave.utils import find_class_path

from .ingestion.raster.base import RasterIngestor
from .preprocessing.raster.base import RasterPreprocessor, RasterStep
from .typing import PipelineInput, PipelineOutput


def dispatch[Output: PipelineOutput](
    method: Callable[..., Output],
) -> Callable[..., Output]:
    """Accept an input object or construct it from keyword fields.

    Decorate a pipeline's `__call__(self, data: PipelineInput, *, ...)` method.
    Declare execution settings as keyword-only parameters. Their names must
    be distinct from the input fields. Both call forms return the same output.
    """
    original = signature(method, eval_str=True)
    receiver, input_parameter, *options = original.parameters.values()
    schema = input_parameter.annotation
    if not isinstance(schema, type) or not issubclass(schema, PipelineInput):
        raise TypeError("Annotate the input with a PipelineInput subclass.")
    if any(option.kind != Parameter.KEYWORD_ONLY for option in options):
        raise TypeError("BasePipeline execution settings must be keyword-only.")

    settings = {option.name for option in options}
    fields = signature(schema).parameters
    conflicts = fields.keys() & (settings | {receiver.name, input_parameter.name})
    if conflicts:
        raise TypeError(
            f"BasePipeline input fields conflict with parameters: {sorted(conflicts)}"
        )

    @wraps(method)
    def call(self: Any, *args: Any, **kwargs: Any) -> Output:
        execution = {}
        for name in settings:
            if name in kwargs:
                execution[name] = kwargs.pop(name)

        if args:
            if len(args) != 1 or not isinstance(args[0], schema):
                raise TypeError(f"Pass one {schema.__name__} or use keyword fields.")
            if kwargs:
                raise TypeError(
                    "Pass either an input object or its fields. Received both."
                )
            data = args[0]
        else:
            data = schema(**kwargs)
        return method(self, data, **execution)

    parameters = [
        receiver.replace(kind=Parameter.POSITIONAL_ONLY),
        input_parameter.replace(kind=Parameter.POSITIONAL_ONLY, default=None),
        *fields.values(),
        *options,
    ]
    setattr(call, "__signature__", original.replace(parameters=parameters))
    return call


def serialize_pipeline_argument(arg: Any) -> Any:
    """Keep plain values and describe stages by class path and constructor arguments.

    A stage exposes the settings needed to reconstruct it as attributes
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
            RasterIngestor,
            RasterPreprocessor,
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


def load_stages(
    pipeline_class: type, config: dict[str, Any], *, skip: set[str | int]
) -> dict[str, Any]:
    """Restore nested stages and decode constructor values from JSON."""
    parser = ArgumentParser(exit_on_error=False)
    parser.add_class_arguments(pipeline_class, skip=skip)
    return vars(parser.instantiate_classes(parser.parse_object(config)))
