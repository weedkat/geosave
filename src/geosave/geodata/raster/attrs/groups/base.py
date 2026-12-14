"""Read and write related attributes as one validated value.

Each group is a pydantic model. `from_attrs` reads its keys from native
attrs and `attrs.stamp_attrs` writes them.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, ClassVar, Self

import numpy as np
import orjson
from pydantic import (
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    ModelWrapValidatorHandler,
    PlainSerializer,
    PrivateAttr,
    model_validator,
)
from xarray.core.utils import dict_equiv, equivalent


def decode(value: object) -> object:
    """Read GDAL text and NumPy attributes as native Python values.

    Args:
        value: Attribute value, optionally JSON text or a NumPy scalar or array.

    Returns:
        Parsed JSON value, a NumPy value in Python form, or the original
        value when neither conversion applies. Non-JSON strings stay strings.
    """
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()

    if isinstance(value, str):
        try:
            return orjson.loads(value)
        except orjson.JSONDecodeError:
            return value

    return value


# GDAL tags are text; Zarr, NetCDF and memory are native. Both read the same.
type Decoded[T] = Annotated[T, BeforeValidator(decode)]


def _json_text(value: object) -> str:
    """Store mappings and lists of strings as text across raster formats."""
    return orjson.dumps(value).decode()


type JsonAttr[T] = Annotated[Decoded[T], PlainSerializer(_json_text)]


class AttrsGroup(BaseModel):
    """A set of attr keys read and written as one validated value.

    A group owns its keys, validation and serialization. Combining attrs
    belongs to xarray and does not depend on group membership.

    Attributes:
        KEYS: Every key the group reads; stamping replaces all of them.
    """

    # Groups are values; the other keys of an attrs mapping are none of theirs.
    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)

    KEYS: ClassVar[tuple[str, ...]] = ()

    _field_keys: ClassVar[dict[str, tuple[str, ...]]] = {}

    # CF decoding takes its float dtype from the scale and offset. Flag values
    # need the band's dtype. Keep that precision alongside the Python values.
    _numpy_values: dict[str, Any] = PrivateAttr(default_factory=dict)

    # Pydantic calls this once a subclass's fields exist; `__init_subclass__`
    # runs too early to see them. A field may be stored under an alias, such as
    # a CF or GDAL attr name, or under several (`AliasChoices`), so `KEYS` is
    # the attr names the group reads, not the Python field names.
    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)

        cls._field_keys = {}
        keys: list[str] = []
        for name, field in cls.model_fields.items():
            alias = field.validation_alias
            if isinstance(alias, AliasChoices):
                names = tuple(str(choice) for choice in alias.choices)
            elif isinstance(alias, str):
                names = (alias,)
            else:
                names = (name,)

            cls._field_keys[name] = names
            keys.extend(names)

        cls.KEYS = tuple(keys)

    @model_validator(mode="wrap")
    @classmethod
    def _retain_numpy_types(
        cls, data: Any, handler: ModelWrapValidatorHandler[Self]
    ) -> Self:
        """Retain numeric precision for constructor arguments and stored attrs alike."""
        group = handler(data)
        if not isinstance(data, Mapping):
            return group

        for name, keys in cls._field_keys.items():
            value = data.get(name)
            for key in keys:
                if key in data:
                    value = data[key]
                    break

            if (
                not isinstance(value, (np.generic, np.ndarray))
                or value.dtype.kind not in "biuf"
            ):
                continue

            # NetCDF can return a one-element list as a NumPy scalar.
            if isinstance(getattr(group, name), list):
                value = np.atleast_1d(value)

            group._numpy_values[name] = value

        return group

    @classmethod
    def is_stated_in(cls, attrs: Mapping[Any, Any]) -> bool:
        """Say whether the attrs state any key of the group.

        Args:
            attrs: Attribute mapping to inspect, including accepted aliases.

        Returns:
            True when at least one group key is present, even if its value
            would fail validation. No values are parsed.
        """
        return any(key in attrs for key in cls.KEYS)

    @classmethod
    def from_attrs(cls, attrs: Mapping[Any, Any]) -> Self | None:
        """Read the group from attrs, None where they state none of its keys.

        Args:
            attrs: Native attributes. Only the group's storage keys in `KEYS`
                participate in validation.

        Returns:
            Validated group, or None when no group key is present.

        Raises:
            ValueError: The attrs state the group invalidly.
        """
        stored = {key: attrs[key] for key in cls.KEYS if key in attrs}
        if not stored:
            return None

        return cls.model_validate(stored)

    def to_attrs(self) -> dict[str, Any]:
        """Return the stored attributes, omitting unset and default fields.

        Unchanged NumPy values retain their dtype even at the field's
        default. A list read from a single numeric value is written as a
        one-element array.

        Returns:
            New mapping using serialization aliases: stored NumPy values where
            unchanged, otherwise JSON-compatible values.
        """
        written = self.model_dump(
            by_alias=True, mode="json", exclude_defaults=True, exclude_none=True
        )

        for name, stored in self._numpy_values.items():
            value = getattr(self, name)
            original = stored.tolist()
            if value is None or isinstance(value, list) != isinstance(original, list):
                continue

            if equivalent(value, original):
                field = type(self).model_fields[name]
                written[field.serialization_alias or field.alias or name] = stored

        return written

    # Defining `__eq__` makes a group unhashable on purpose: NaN equals NaN here
    # but hashes by identity, and a dict-valued field cannot hash at all.
    def __eq__(self, other: object) -> bool:
        """Compare the attrs each group writes, treating NaN as equal to NaN.

        Args:
            other: Value to compare with this group.

        Returns:
            True when both groups have the same concrete type and serialize
            equivalent attrs; False when those attrs differ. Returns
            NotImplemented for another type so Python can try its comparison.
        """
        if type(other) is not type(self):
            return NotImplemented

        return dict_equiv(self.to_attrs(), other.to_attrs())
