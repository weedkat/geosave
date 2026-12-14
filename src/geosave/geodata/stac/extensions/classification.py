"""Classification extension: the classes a band's pixel values name."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import TypedDict, cast

import pystac
from pystac.extensions.classification import (
    AssetClassificationExtension,
    Classification,
    ClassificationExtension,
)
from pystac.extensions.raster import RasterBand

import geosave.geodata.raster.attrs as attrs
from geosave.geodata.stac.extensions.raster import read_band

# What the schema lets a class be named.
_CLASS_NAME = re.compile(r"[0-9A-Za-z_-]+")


def build_classes(flags: attrs.CFFlags | None) -> list[Classification] | None:
    """Build the classes a Raster band lists from its CF flags and colour hints.

    Args:
        flags: CF flags of the band's variable or file band.

    Returns:
        Its classes, or None where there are no flags or they list bit masks,
        whose offset, length and names CF does not state.

    Raises:
        ValueError: A class name carries a character the schema refuses.

    Examples:
        >>> [c.name for c in build_classes(label.label.gs.flags)]
        ['background', 'forest']
    """
    if flags is None:
        return None

    class_map = flags.class_map
    if class_map is None:
        return None

    hints = {}
    if flags.color_hints is not None:
        hints = dict(zip(class_map, flags.color_hints, strict=True))

    return _classes(class_map, hints)


class ClassificationAttrs(TypedDict, total=False):
    """CF enumeration and colour hints translated from class metadata."""

    flag_values: list[int]
    flag_meanings: str
    color_hints: str


def read_attrs(asset: pystac.Asset, index: int) -> ClassificationAttrs:
    """Translate a Raster band's classification into CF flags and colour attrs."""
    band = read_band(asset, index)
    classes = ClassificationExtension.ext(band).classes
    if classes is None:
        classes = AssetClassificationExtension(asset).classes
    if not classes:
        return {}

    class_map = {entry.value: entry.name for entry in classes}
    color_map = {
        entry.value: entry.color_hint
        for entry in classes
        if entry.color_hint is not None
    }

    flags = attrs.CFFlags.model_validate(
        {"class_map": class_map, "color_map": color_map}
    )
    return cast("ClassificationAttrs", flags.to_attrs())


def _classes(
    class_map: Mapping[int, str], hints: Mapping[int, str]
) -> list[Classification]:
    """Spell classes and their colour hints as Classification classes."""
    classes = []
    for value, name in class_map.items():
        if not _CLASS_NAME.fullmatch(name):
            raise ValueError(
                f"class name {name!r} for value {value} carries a character STAC "
                f"refuses; use only letters, digits, '-' and '_'"
            )
        hint = hints.get(value)
        classes.append(Classification.create(value=value, name=name, color_hint=hint))
    return classes


def write_band(
    asset: pystac.Asset,
    band: RasterBand,
    flags: attrs.CFFlags | None,
) -> None:
    """Attach CF flags as classes to a band and declare the schema on its owner."""
    if classes := build_classes(flags):
        ClassificationExtension.ext(band).apply(classes=classes)
        ClassificationExtension.ext(asset, add_if_missing=True)
