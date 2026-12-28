"""Translate between raster Datasets and GeoTIFF bands.

GeoTIFF band descriptions carry the variable names.
Opening pixels and indexing STAC assets share the same file header.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import PurePath
from typing import Any, Self

import numpy as np
import orjson
import xarray as xr
from odc.geo.geobox import GeoBox
from rasterio.dtypes import check_dtype
from rasterio.enums import ColorInterp
from rasterio.io import DatasetReader
from xarray.core.utils import equivalent

from geosave.errors import RasterValidationError
from geosave.geodata.conventions import (
    BAND_DIMENSION,
    END_DATETIME,
    FLAG_KEYS,
    PACKING_KEYS,
    START_DATETIME,
    TIME_COORDINATE,
)
from geosave.utils.timespan import Timespan

# These fields describe all values on a stack. Other band attrs become coordinates.
SHARED_BAND_ATTRS = (*PACKING_KEYS, *FLAG_KEYS, "units")

# The text GDAL writes in the TIFF datetime tag, whole seconds only.
_GDAL_DATETIME_FORMAT = "%Y:%m:%d %H:%M:%S"
RGB = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)

# ACDD attrs and the baseline TIFF tags GDAL writes them as, which any TIFF
# reader shows; other attrs go to GDAL's private metadata XML.
_TIFF_TAGS = {
    "title": "TIFFTAG_DOCUMENTNAME",
    "summary": "TIFFTAG_IMAGEDESCRIPTION",
    "license": "TIFFTAG_COPYRIGHT",
    "institution": "TIFFTAG_ARTIST",
}


@dataclass(frozen=True)
class _GeoTIFFBand:
    """One GDAL band, identified by its one-based position in the file."""

    index: int
    dtype: np.dtype
    description: str | None
    scale: float
    offset: float
    unit: str | None
    colorinterp: ColorInterp | None
    tags: dict[str, str]

    @property
    def name(self) -> str:
        """Use the native band description or rioxarray's positional name."""
        return self.description or f"band_{self.index}"

    @property
    def center_wavelength(self) -> float | None:
        """Convert the wavelength tag from text."""
        text = self.tags.get("center_wavelength")
        return None if text is None else float(text)

    @property
    def full_width_half_max(self) -> float | None:
        """Convert the spectral width tag from text."""
        text = self.tags.get("full_width_half_max")
        return None if text is None else float(text)

    @property
    def extra_tags(self) -> dict[str, str]:
        """Keep custom tags alongside the native calibration and description."""
        return {
            key: value
            for key, value in self.tags.items()
            if key not in PACKING_KEYS
            and key not in FLAG_KEYS
            and not key.startswith("STATISTICS_")
        }


@dataclass(frozen=True)
class GeoTIFFMetadata:
    """The grid, shared nodata code, file tags and ordered bands of one GeoTIFF."""

    grid: GeoBox
    nodata: int | float | None
    tags: dict[str, str]
    bands: tuple[_GeoTIFFBand, ...]
    is_cog: bool = False

    @classmethod
    def from_reader(cls, src: DatasetReader) -> Self:
        """Read native metadata while the file is open, without reading pixels."""
        tags = src.tags()
        # Rasterio obtains each of these properties for all bands at once.
        descriptions, units = src.descriptions, src.units
        scales, offsets = src.scales, src.offsets
        dtypes, roles = src.dtypes, src.colorinterp
        bands = []
        for i, index in enumerate(src.indexes):
            band_tags = src.tags(index)
            bands.append(
                _GeoTIFFBand(
                    index=index,
                    dtype=np.dtype(dtypes[i]),
                    description=descriptions[i],
                    scale=scales[i],
                    offset=offsets[i],
                    unit=units[i] or band_tags.get("units", tags.get("units")),
                    colorinterp=roles[i],
                    tags=band_tags,
                )
            )

        return cls(
            GeoBox.from_rio(src),
            src.nodata,
            tags,
            tuple(bands),
            is_cog=src.tags(ns="IMAGE_STRUCTURE").get("LAYOUT") == "COG",
        )

    def band_flags(self, band: _GeoTIFFBand) -> dict[str, Any]:
        """Band tags override the file legend one field at a time."""
        tags = self.tags | band.tags
        flags: dict[str, Any] = {key: tags[key] for key in FLAG_KEYS if key in tags}
        for key in ("flag_values", "flag_masks"):
            if key in flags:
                flags[key] = np.array(orjson.loads(flags[key]), dtype=band.dtype)
        return flags

    def dataset_attrs(self) -> dict[str, Any]:
        """Restore Dataset attributes, leaving time and band metadata to their owners."""
        fields: dict[str, Any] = dict(self.tags)
        for key, tag in _TIFF_TAGS.items():
            if tag in fields and key not in fields:
                fields[key] = fields.pop(tag)
        for key in (
            "TIFFTAG_SOFTWARE",
            "TIFFTAG_DATETIME",
            "time_coverage_start",
            "time_coverage_end",
            "rgb",
            *SHARED_BAND_ATTRS,
        ):
            fields.pop(key, None)

        channels = {band.colorinterp: band.name for band in self.bands}
        if all(role in channels for role in RGB):
            fields["rgb"] = tuple(channels[role] for role in RGB)
        return fields

    def write_time(self, raster: xr.Dataset, filename: str) -> xr.Dataset:
        """Date the raster from TIFF tags or its filename, with ACDD time bounds."""
        instant = None
        if stamp := self.tags.get("TIFFTAG_DATETIME"):
            try:
                instant = np.datetime64(datetime.strptime(stamp, _GDAL_DATETIME_FORMAT))  # noqa: DTZ007
            except ValueError:
                pass

        if instant is None:
            # A filename can name several dates. Use the earliest as the label.
            starts = []
            for token in re.split(r"[_-]", PurePath(filename).stem):
                try:
                    start = Timespan.parse(token).start
                except ValueError:
                    continue
                starts.append(start)
            if starts:
                instant = np.datetime64(min(starts))

        start, end = _parse_time_coverage(
            self.tags.get("time_coverage_start"), self.tags.get("time_coverage_end")
        )
        if start is None or end is None:
            if instant is None:
                return raster
            return raster.assign_coords({TIME_COORDINATE: instant})

        # Equal endpoints record an instant more precisely than TIFFTAG_DATETIME.
        if start == end:
            return raster.assign_coords({TIME_COORDINATE: start})

        # A period without its own label is labelled by its start.
        label = start if instant is None else instant
        return raster.assign_coords(
            {
                TIME_COORDINATE: label.astype("datetime64[ns]"),
                START_DATETIME: start.astype("datetime64[ns]"),
                END_DATETIME: end.astype("datetime64[ns]"),
            }
        )


def prepare_geotiff(raster: xr.Dataset, *, tiff_tags: bool) -> xr.Dataset:
    """Snapshot a single observation and prepare rioxarray tags before pixel reads."""
    names = raster.gs.spatial_vars
    if not names:
        raise RasterValidationError("A GeoTIFF needs at least one spatial variable")

    if TIME_COORDINATE in raster[list(names)].dims:
        if raster.sizes[TIME_COORDINATE] != 1:
            raise ValueError("one GeoTIFF holds one instant; select one observation")
        raster = raster.squeeze(TIME_COORDINATE)

    time_tags = _time_tags(raster)
    raster = raster[list(names)]
    first = _validate_bands(raster)
    tags = _dataset_tags(raster, time_tags, tiff_tags=tiff_tags)
    for key in FLAG_KEYS:
        if key in first.attrs:
            tags[key] = _format_tag(first.attrs[key])

    # rioxarray writes a sequence of long names as native GDAL descriptions.
    tags["long_name"] = list(map(str, raster.data_vars))
    tags["band_tags"] = [_band_tags(band) for band in raster.data_vars.values()]
    raster.attrs = tags
    return raster


def _validate_bands(raster: xr.Dataset) -> xr.DataArray:
    """Check file constraints and return the band defining the shared encoding."""
    _check_regular_grid(raster)
    first = next(iter(raster.data_vars.values()))

    dtype = np.dtype(first.encoding.get("dtype", first.dtype))
    if not check_dtype(dtype):
        raise ValueError(f"Unsupported GeoTIFF storage dtype {dtype}")
    if (dtype.kind, (first.encoding | first.attrs).get("_Unsigned")) in {
        ("i", "true"),
        ("u", "false"),
    }:
        raise ValueError(
            "GeoTIFF cannot represent the netCDF _Unsigned reinterpretation. "
            "Cast the values to their intended integer dtype before writing."
        )

    spatial_dims = set(raster.gs.spatial_dims)
    for index, band in enumerate(raster.data_vars.values()):
        if set(band.dims) != spatial_dims:
            raise RasterValidationError(
                "GeoTIFF needs one variable per band with two spatial "
                f"dimensions. Got {band.dims}.",
                variable=band.name,
            )
        if index > 0:
            _check_shared_fields(first, band)

    return first


def _check_regular_grid(raster: xr.Dataset) -> None:
    """Refuse gaps between pixels, which a file's transform would close up.

    ODC reads the spacing from the first two pixel centres only, so a selection
    such as `isel(x=[0, 1, 3])` still has a grid.
    """
    for dim in raster.gs.spatial_dims:
        centers = raster[dim].values
        even = np.linspace(centers[0], centers[-1], len(centers))
        step = abs(even[1] - even[0]) if len(even) > 1 else 0
        if not np.allclose(centers, even, rtol=0, atol=step * 1e-6):
            raise RasterValidationError(
                f"The pixels along {dim!r} are not evenly spaced. Keep the masked "
                "rows and columns, or reproject onto a regular grid."
            )


def _dataset_tags(
    raster: xr.Dataset, time_tags: dict[str, str], *, tiff_tags: bool
) -> dict[str, Any]:
    """Translate observation dates and optional baseline TIFF tags."""
    tags: dict[str, Any] = {
        key: value
        for key, value in raster.attrs.items()
        if value is not None
        and key not in SHARED_BAND_ATTRS
        and key not in ("time_coverage_start", "time_coverage_end")
    }
    tags.update(time_tags)
    if tiff_tags:
        from importlib.metadata import version

        for key, tag in _TIFF_TAGS.items():
            if key in tags:
                tags[tag] = tags.pop(key)
        tags["TIFFTAG_SOFTWARE"] = f"geosave {version('geosave')}"

    return tags


def _band_tags(variable: xr.DataArray) -> dict[str, Any]:
    """Leave calibration, flags and units to their native storage fields."""
    keys = variable.attrs.keys() - SHARED_BAND_ATTRS
    check_band_attr_names(variable, keys)
    return {key: variable.attrs[key] for key in keys if variable.attrs[key] is not None}


def _check_shared_fields(first: xr.DataArray, band: xr.DataArray) -> None:
    """GeoSave writes one pixel dtype, encoding and legend for the whole file."""
    if band.dtype != first.dtype:
        raise RasterValidationError(
            f"Its dtype {band.dtype} differs from {first.dtype} of "
            f"{first.name!r}. Cast the bands to a common dtype first.",
            variable=band.name,
        )
    key = find_shared_difference(first, band)
    # A GeoTIFF band stores its own units.
    if key is not None and key != "units":
        raise RasterValidationError(
            f"Its {key} differs from {first.name!r}. Write bands with "
            "different metadata to separate files.",
            variable=band.name,
        )
    for key in ("dtype", *PACKING_KEYS):
        if not equivalent(first.encoding.get(key), band.encoding.get(key)):
            raise RasterValidationError(
                f"Its encoding {key} differs from {first.name!r}. Use the same "
                "storage dtype and CF packing or write separate files.",
                variable=band.name,
            )


def _format_tag(value: Any) -> str:
    """Store text verbatim and other attribute values as JSON in GDAL tags."""
    if isinstance(value, str):
        return value
    return orjson.dumps(value, option=orjson.OPT_SERIALIZE_NUMPY).decode()


def _parse_time_coverage(
    start: str | None, end: str | None
) -> tuple[np.datetime64 | None, np.datetime64 | None]:
    """Parse optional ACDD bounds from TIFF tags."""

    def parse_bound(name: str, text: str | None) -> np.datetime64 | None:
        if text is None:
            return None
        try:
            instant = np.datetime64(text)
        except ValueError:
            instant = np.datetime64("NaT")
        if np.isnat(instant):
            raise ValueError(f"{name} {text!r} is not an ISO 8601 date or time")
        return instant

    first = parse_bound("time_coverage_start", start)
    last = parse_bound("time_coverage_end", end)
    if first is not None and last is not None and last < first:
        raise ValueError(
            f"time_coverage_end {end!r} is before time_coverage_start {start!r}"
        )
    return first, last


def _time_tags(raster: xr.Dataset) -> dict[str, str]:
    """State the scalar time as `TIFFTAG_DATETIME` and its period as ACDD attrs.

    A TIFF has no coordinates. `TIFFTAG_DATETIME` holds whole seconds;
    its period becomes ACDD `time_coverage_start` and `time_coverage_end`.
    Equal endpoints keep the fractional seconds of an instant.

    Raises:
        ValueError: `time` is not a datetime, or is NaT.
    """
    time = raster.coords.get(TIME_COORDINATE)
    # A remaining time axis belongs to nonspatial variables, which are not stored.
    if time is None or time.ndim:
        return {}

    instant = time.values
    if not isinstance(instant, np.datetime64):
        raise ValueError(
            f"the time coordinate must be a datetime to be stored in a GeoTIFF, "
            f"got {type(instant).__name__}. Convert it with pd.to_datetime first"
        )
    if np.isnat(instant):
        raise ValueError("a GeoTIFF observation time cannot be NaT")

    stamp = instant.astype("datetime64[s]").item()
    tags = {"TIFFTAG_DATETIME": stamp.strftime(_GDAL_DATETIME_FORMAT)}

    if START_DATETIME in raster.coords and END_DATETIME in raster.coords:
        endpoints = np.array(
            [raster[START_DATETIME].values, raster[END_DATETIME].values]
        )
    elif instant != instant.astype("datetime64[s]"):
        # The TIFF tag drops fractions of a second.
        endpoints = np.array([instant, instant])
    else:
        return tags

    start, end = np.datetime_as_string(endpoints, unit="auto").tolist()
    _parse_time_coverage(start, end)
    return {**tags, "time_coverage_start": start, "time_coverage_end": end}


def find_shared_difference(first: xr.DataArray, second: xr.DataArray) -> str | None:
    """Return the first field that gives equal pixels a different meaning."""
    for key in SHARED_BAND_ATTRS:
        if not equivalent(first.attrs.get(key), second.attrs.get(key)):
            return key
    return None


def check_band_attr_names(
    raster: xr.DataArray, names: Iterable[str], *, dim: str = BAND_DIMENSION
) -> None:
    """Check that descriptive attributes can become coordinates on the band axis."""
    for name in names:
        if name == dim or name in raster.coords or name in raster.dims:
            raise ValueError(
                f"Band attribute {name!r} would replace a raster coordinate. "
                "Rename the attribute before stacking."
            )
