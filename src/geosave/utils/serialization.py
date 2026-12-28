"""Resolve public class paths and flag non-portable class references."""

import sys
import warnings

# Prefer stable public exports over the modules that implement them.
_PUBLIC_NAMESPACES = (
    "geosave.ml",
    "geosave.ml.torch",
    "geosave.ml.torch.models.modules",
    "geosave.ml.torch.models.architectures",
    "geosave.geodata.raster.products",
)


def find_class_path(cls: type) -> str:
    """Return a class's public import path when available.

    A GeoSave class is named by the public namespace that exports it, such as
    `geosave.ml.torch.SegmentationPipeline`, or by the package exporting the
    module that defines it, such as a task method's
    `geosave.ml.torch.tasks.segmentation.supervised.SemSegModule`; any
    other class by the module that defines it. Only modules already imported
    are searched, so naming a class loads no ML framework.

    Examples:
        >>> find_class_path(SegmentationPipeline)
        'geosave.ml.torch.SegmentationPipeline'
    """
    for namespace in _PUBLIC_NAMESPACES:
        module = sys.modules.get(namespace)
        if module is not None and getattr(module, cls.__name__, None) is cls:
            # Product recipes use the same public path as training configs.
            if namespace == "geosave.geodata.raster.products":
                namespace = "geosave.products"
            return f"{namespace}.{cls.__name__}"

    package = cls.__module__.rpartition(".")[0]
    exporter = sys.modules.get(package)
    if exporter is not None and getattr(exporter, cls.__name__, None) is cls:
        return f"{package}.{cls.__name__}"

    return f"{cls.__module__}.{cls.__qualname__}"


def warn_main_classes(config: object) -> None:
    """Warn once about notebook classes in a saved recipe, including nested stages."""
    paths = []
    pending = [config]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            path = item.get("class_path")
            if isinstance(path, str) and path.startswith("__main__."):
                paths.append(path)
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)

    if paths:
        warnings.warn(
            f"{', '.join(paths)} may be unavailable in another Python session. "
            "To reload elsewhere, make the classes importable and update their "
            "class_path entries in config.json.",
            stacklevel=4,
        )
