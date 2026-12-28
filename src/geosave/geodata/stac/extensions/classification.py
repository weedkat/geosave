"""Classification extension: the classes a band's pixel values name."""

from __future__ import annotations

import re
from collections.abc import Mapping

import pystac
from pystac.extensions.classification import (
    AssetClassificationExtension,
    Classification,
    ClassificationExtension,
)
from pystac.extensions.raster import RasterBand

# What the schema lets a class be named.
_CLASS_NAME = re.compile(r"[0-9A-Za-z_-]+")


def build_classes(
    class_map: Mapping[int, str], color_map: Mapping[int, str]
) -> list[Classification]:
    """Build the classes a Raster band lists.

    Args:
        class_map: Class name by ID, as `band.gs.class_map` returns it.
        color_map: Class colour as `#RRGGBB` by ID. Classes can lack one.

    Returns:
        One STAC class per ID, in the order of `class_map`.

    Raises:
        ValueError: A class name carries a character the schema refuses.

    Examples:
        >>> classes = build_classes({0: "background", 1: "forest"}, {1: "#00A000"})
        >>> [c.name for c in classes]
        ['background', 'forest']
    """
    classes = []
    for value, name in class_map.items():
        if not _CLASS_NAME.fullmatch(name):
            raise ValueError(
                f"class name {name!r} for value {value} carries a character STAC "
                f"refuses; use only letters, digits, '-' and '_'"
            )
        hint = color_map[value].removeprefix("#") if value in color_map else None
        classes.append(Classification.create(value=value, name=name, color_hint=hint))
    return classes


def read_classes(
    asset: pystac.Asset, band: RasterBand
) -> tuple[dict[int, str], dict[int, str]]:
    """Read a band's class names and colours, or those its asset shares."""
    classes = ClassificationExtension.ext(band).classes
    if classes is None:
        classes = AssetClassificationExtension(asset).classes or []

    class_map = {entry.value: entry.name for entry in classes}
    if len(class_map) != len(classes):
        raise ValueError(f"Class IDs must be unique in asset {asset.href!r}")
    color_map = {
        entry.value: entry.color_hint
        for entry in classes
        if entry.color_hint is not None
    }
    return class_map, color_map


def write_band(
    asset: pystac.Asset,
    band: RasterBand,
    classes: list[Classification] | None,
) -> None:
    """Attach classes to a band and declare the schema on its owner."""
    if classes:
        ClassificationExtension.ext(band).apply(classes=classes)
        ClassificationExtension.ext(asset, add_if_missing=True)
