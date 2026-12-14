"""CF variable attributes: description (ch. 3), flags (§3.5), packing (§8.1, §2.5.1)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Any, Literal, Self

import numpy as np
from pydantic import (
    AliasChoices,
    BeforeValidator,
    Field,
    field_validator,
    model_validator,
)
from xarray.core.utils import equivalent

from geosave.geodata.raster.utils.palette import CATEGORY_PALETTE, parse_color

from .base import AttrsGroup, Decoded, JsonAttr, decode


def _type_codes[Group: AttrsGroup](
    group: Group, fields: tuple[str, ...], dtype: np.dtype, *, exact: bool
) -> Group:
    """Cast stored codes while keeping scale and offset in their own precision."""
    stored = group._numpy_values.copy()
    updates = {}
    for name in fields:
        value = getattr(group, name)
        if value is None:
            stored.pop(name, None)
            continue

        try:
            with np.errstate(over="raise"):
                typed = np.asarray(value, dtype=dtype)
        except (FloatingPointError, OverflowError) as error:
            raise OverflowError(f"{name} {value!r} exceeds {dtype}") from error

        # Compare Python numbers. NumPy can round the reference integer too.
        if (exact or dtype.kind in "biu") and not equivalent(value, typed.tolist()):
            raise ValueError(f"{name} {value!r} does not fit {dtype} exactly")

        stored[name] = typed[()]
        if not exact:
            updates[name] = typed.tolist()

    result = group.model_copy(update=updates)
    result._numpy_values = stored

    return result


class CFDescription(AttrsGroup):
    """Say what one variable's values are, as CF chapter 3 describes data.

    Find variables by these names with `.cf.standard_names` or
    `ds.cf["<standard name>"]`; this group reads them for one variable.

    Attributes:
        long_name: Human-readable name, as `"Red reflectance"`.
        standard_name: CF standard name, as `"surface_bidirectional_reflectance"`.
        units: UDUNITS unit, as `"1"` or `"m"`.

    Examples:
        >>> ds["B04"].gs.description.units
        '1'
    """

    long_name: str | None = None
    standard_name: str | None = None
    units: str | None = None


class CFPacking(AttrsGroup):
    """State how one variable's stored values decode to physical values.

    Missing codes and valid limits use the stored dtype. GeoSave checks
    these before xarray applies the scale and offset (CF §2.5.1 and §8.1).

    These fields live in attrs while pixels hold stored values. Decoding
    moves consumed fields into encoding for the reverse conversion.

    Attributes:
        scale_factor: Multiplier applied to each stored value, never 0.
        add_offset: Value added after scaling.
        fill_value: Stored missing-value sentinel, written as `_FillValue`.
            ODC's `nodata` spelling is also accepted when reading.
        missing_value: Additional CF missing value or values.
        valid_min: Smallest valid stored value.
        valid_max: Largest valid stored value.
        valid_range: Smallest and largest valid stored values.
        unsigned: `"true"` where signed integers store unsigned values, as
            the netCDF `_Unsigned` convention says; native CF decoding reads
            it with the packing.

    Examples:
        >>> ds["B04"].gs.packing.scale_factor
        0.0001
    """

    scale_factor: Decoded[float] = 1.0
    add_offset: Decoded[float] = 0.0
    fill_value: Decoded[int | float] | None = Field(
        default=None,
        validation_alias=AliasChoices("_FillValue", "nodata"),
        serialization_alias="_FillValue",
    )
    missing_value: Decoded[int | float | list[int | float]] | None = None
    valid_min: Decoded[int | float] | None = None
    valid_max: Decoded[int | float] | None = None
    valid_range: Decoded[list[int | float]] | None = Field(
        default=None, min_length=2, max_length=2
    )
    unsigned: Literal["true", "false"] | None = Field(default=None, alias="_Unsigned")

    @property
    def nodata(self) -> int | float | None:
        """Return the declared fill, or a single missing code if there is no fill.

        Multiple missing codes identify pixels to exclude but do not specify
        which code should be written into a newly masked pixel.
        """
        if self.fill_value is not None:
            return self.fill_value

        if isinstance(self.missing_value, list):
            return self.missing_value[0] if len(self.missing_value) == 1 else None

        return self.missing_value

    @property
    def valid_bounds(self) -> tuple[int | float | None, int | float | None]:
        """Return inclusive bounds in stored units, with None for an open end."""
        if self.valid_range is not None:
            return self.valid_range[0], self.valid_range[1]

        return self.valid_min, self.valid_max

    def for_dtype(self, dtype: np.dtype) -> Self:
        """Type the missing codes and validity bounds for one stored band.

        Args:
            dtype: Stored pixel dtype, before applying scale and offset.

        Returns:
            Packing with codes in the band's precision. Scale and offset
            retain the precision used to decode the pixels.

        Raises:
            ValueError: An integer band would change a code or bound.
            OverflowError: A code or bound lies outside the band's range.
        """
        return _type_codes(
            self,
            ("fill_value", "missing_value", "valid_min", "valid_max", "valid_range"),
            dtype,
            exact=False,
        )

    @model_validator(mode="after")
    def _check_valid_bounds(self) -> Self:
        """Require a single, ordered declaration of the valid interval."""
        if self.valid_range is not None and (
            self.valid_min is not None or self.valid_max is not None
        ):
            raise ValueError("Use valid_range or valid_min and valid_max separately")

        low, high = self.valid_bounds
        minimum = low if low is not None else -np.inf
        maximum = high if high is not None else np.inf
        if not minimum <= maximum:
            raise ValueError("valid_min must be at or below valid_max")

        return self

    @model_validator(mode="before")
    @classmethod
    def _check_fill_aliases(cls, data: Any) -> Any:
        """Reject disagreeing CF and ODC spellings of the same sentinel."""
        if isinstance(data, dict) and {"_FillValue", "nodata"} <= data.keys():
            cf, odc = decode(data["_FillValue"]), decode(data["nodata"])
            if not equivalent(cf, odc):
                raise ValueError(
                    f"The attrs give _FillValue as {cf!r} but nodata as {odc!r}; "
                    "both must describe the same missing value."
                )
        return data

    @field_validator("scale_factor")
    @classmethod
    def _check_scale_factor_not_zero(cls, scale_factor: float) -> float:
        """Refuse a zero scale factor, which decodes every stored value to the offset."""
        if scale_factor == 0:
            raise ValueError(
                "scale_factor cannot be 0, because every stored value would decode "
                "to the same number. Use the multiplier that converts stored values "
                "to physical ones, such as 0.0001 for Sentinel-2 reflectance."
            )
        return scale_factor


def _color_hint(color: Sequence[int] | str) -> str:
    """Spell one STAC colour hint from hex or RGB channels."""
    red, green, blue = parse_color(color)

    return f"{red:02X}{green:02X}{blue:02X}"


type _ColorHint = Annotated[str, BeforeValidator(_color_hint)]


class CFFlags(AttrsGroup):
    """Say what a label variable's pixel values mean, as CF flags (§3.5).

    `flag_values` enumerates the values a pixel takes. `flag_masks` identifies
    the bits that carry flags. Both read as lists, even when NetCDF stores
    a single number. `flag_meanings` names the entries in order.

    `class_map` maps stored values to class names and `color_map` maps them
    to colours. Pass these mappings to construct a legend. The stored
    `color_hints` follow the STAC classification extension's `color_hint`
    convention.

        flag_values    [0, 1, 2]
        flag_meanings  "water forest crop"
        color_hints    ["0000FF", "00FF00", "FFFF00"]

    Attributes:
        flag_values: Stored class values, ascending and unique without masks;
            masked values may repeat when their masks differ.
        flag_masks: Bit masks, for values packing several flags at once.
        flag_meanings: Space-separated class names, in listing order.
        color_hints: One ``RRGGBB`` colour per flag value, in listing order.

    Raises:
        ValueError: Names and values differ in number or only one is set,
            `flag_values` is not ascending and unique, a class name carries
            whitespace, or a value does not fit the band's dtype.

    Examples:
        >>> ds["label"].gs.flags.class_map
        {0: 'bg', 1: 'palm'}
    """

    flag_values: list[int] | None = None
    flag_masks: list[int] | None = None
    flag_meanings: str | None = None
    color_hints: JsonAttr[list[_ColorHint]] | None = None

    @field_validator("flag_values", "flag_masks", mode="before")
    @classmethod
    def _read_flag_list(cls, values: Any) -> Any:
        """Read a single stored class value or bit mask as a one-element list."""
        values = decode(values)
        if isinstance(values, (int, float)):
            return [values]

        return values

    @property
    def class_map(self) -> dict[int, str] | None:
        """Return each pixel value mapped to its class, None for a bitfield or colours only."""
        if (
            self.flag_masks is not None
            or self.flag_values is None
            or self.flag_meanings is None
        ):
            return None
        return dict(zip(self.flag_values, self.flag_meanings.split(), strict=True))

    def for_dtype(self, dtype: np.dtype) -> Self:
        """Type class values and masks without changing the IDs they represent.

        Args:
            dtype: Pixel dtype to store the flags in.

        Returns:
            Flags whose numeric attrs have the band's dtype.

        Raises:
            ValueError: A class value or mask would overflow or round.
        """
        try:
            return _type_codes(self, ("flag_values", "flag_masks"), dtype, exact=True)
        except OverflowError as error:
            raise ValueError(str(error)) from error

    def check_dtype(self, dtype: np.dtype) -> None:
        """Refuse class values or bit masks that would change in this pixel dtype."""
        self.for_dtype(dtype)

    @property
    def color_map(self) -> dict[int, str] | None:
        """Return each class's ``#RRGGBB`` colour, or None without classes.

        A class without a stated hint takes the `CATEGORY_PALETTE` colour at its
        position, so it keeps that colour whichever classes are listed.

        Examples:
            >>> flags = CFFlags(class_map={0: "water"}, color_map={0: "#0000ff"})
            >>> flags.color_map
            {0: '#0000FF'}
        """
        class_map = self.class_map
        if class_map is None:
            return None

        color_map = {}
        for position, value in enumerate(class_map):
            if self.color_hints is not None:
                color_map[value] = f"#{self.color_hints[position]}"
            else:
                default = CATEGORY_PALETTE[position % len(CATEGORY_PALETTE)]
                color_map[value] = f"#{_color_hint(default)}"
        return color_map

    @model_validator(mode="before")
    @classmethod
    def _expand_maps(cls, data: Any) -> Any:
        """Convert class and colour maps to CF flags and optional colour hints.

        Fill gaps in a partial colour map from the default category palette.
        """
        if not isinstance(data, dict):
            return data

        # AttrsGroup ignores unknown keys, which would silently drop the legend.
        if "classes" in data or "colors" in data:
            raise ValueError(
                "Use class_map for class names and color_map for colours in CFFlags."
            )

        if data.get("class_map") is None:
            return data

        given = dict(data)
        class_map = given.pop("class_map")
        color_map = given.pop("color_map", None)

        invalid_names = sorted(
            name for name in class_map.values() if name.split() != [name]
        )
        if invalid_names:
            raise ValueError(
                f"Class names {invalid_names} are empty or contain spaces, which the CF "
                f"flag_meanings format cannot store. Use single words such as "
                f"'tall_grass'."
            )

        values = sorted(class_map)
        given["flag_values"] = values
        given["flag_meanings"] = " ".join(class_map[value] for value in values)
        if not color_map:
            return given

        unknown_ids = sorted(set(color_map) - set(class_map))
        if unknown_ids:
            raise ValueError(
                f"The colours name pixel values {unknown_ids}, but no class has "
                f"those values (the classes are {values}). Add the missing "
                "classes or remove their colours."
            )

        hints = []
        for position, value in enumerate(values):
            default = CATEGORY_PALETTE[position % len(CATEGORY_PALETTE)]
            hints.append(color_map.get(value, default))
        given["color_hints"] = hints
        return given

    @model_validator(mode="after")
    def _check_names_match_values(self) -> Self:
        """Require one class name for each pixel value or bit mask listed."""
        names = [] if self.flag_meanings is None else self.flag_meanings.split()
        listings = {"pixel values": self.flag_values, "bit masks": self.flag_masks}
        listings = {label: listed for label, listed in listings.items() if listed}

        if listings and not names:
            raise ValueError(
                f"The flags lists {' and '.join(listings)} but names no classes. "
                f"Give each class a name."
            )
        if names and not listings:
            raise ValueError(
                f"The flags names the classes {names} but lists no pixel values. "
                f"Give each class the pixel value it stands for."
            )
        for label, listed in listings.items():
            if len(listed) != len(names):
                raise ValueError(
                    f"The flags lists {len(listed)} {label} but {len(names)} class "
                    f"names. Each class needs exactly one name and one of the {label}."
                )
        return self

    @model_validator(mode="after")
    def _check_one_hint_per_value(self) -> Self:
        """Require one colour hint for each enumerated pixel value."""
        if self.color_hints is None:
            return self
        if self.flag_values is None or self.flag_masks is not None:
            raise ValueError(
                "Colour hints colour enumerated classes; these flags list no "
                "flag_values, or list bit masks."
            )
        if len(self.color_hints) != len(self.flag_values):
            raise ValueError(
                f"The flags lists {len(self.flag_values)} pixel values but "
                f"{len(self.color_hints)} colour hints. Give each class one colour."
            )
        return self

    @model_validator(mode="after")
    def _check_values_ascending(self) -> Self:
        """Require pixel values in ascending order without repeats."""
        values = self.flag_values
        if (
            self.flag_masks is None
            and values is not None
            and values != sorted(set(values))
        ):
            raise ValueError(
                f"The flags's pixel values {values} must be ascending with no "
                f"repeats. Sort the classes by pixel value and remove duplicates."
            )
        return self
