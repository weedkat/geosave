"""Discover TensorDict modules and task architectures.

Importing the component and architecture packages runs the built-in registration decorators.
"""

from . import architectures, modules
from .catalog import (
    ModuleInfo,
    describe_module,
    list_encoder_weights,
    list_models,
    list_modules,
)
from .composition.builder import ModelBuilder
from .composition.model import Model
from .composition.module import Module
from .composition.published import Published
from .registry import (
    CLASSIFICATION,
    DECODER,
    DETECTION,
    ENCODER,
    HEAD,
    REGRESSION,
    SEGMENTATION,
    Registry,
)

__all__ = [
    "CLASSIFICATION",
    "DECODER",
    "SEGMENTATION",
    "REGRESSION",
    "DETECTION",
    "ENCODER",
    "HEAD",
    "Model",
    "ModelBuilder",
    "Module",
    "ModuleInfo",
    "Published",
    "Registry",
    "architectures",
    "modules",
    "describe_module",
    "list_encoder_weights",
    "list_models",
    "list_modules",
]
