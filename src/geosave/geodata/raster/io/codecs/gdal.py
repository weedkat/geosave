"""Convert a Dataset to a rioxarray band stack and restore it from GDAL metadata.

`dataset_to_band_stack` prepares the pixels and tags for `DataArray.rio.to_raster`.
`read_raster_properties` collects the native metadata that `band_stack_to_dataset` needs
to restore each band as a named variable.

    stack attrs          <-> file tags (and TIFFTAG_* with tiff_tags)
    scalar time coords   <-> TIFFTAG_DATETIME, ACDD coverage tags
    band labels          <-> band tag `variable_name`
    band coords          <-> band tags; `long_name` <-> band description
    units                <-> file tag and GDAL band unit
    Display.rgb          <-> file tag and colour interpretation
    CFFlags colours      <-> file tags and colour table
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import PurePath
from typing import Any

import numpy as np
import orjson
import xarray as xr
from odc.geo.geobox import GeoBox
from odc.geo.xr import xr_coords
from rasterio.dtypes import check_dtype
from rasterio.enums import ColorInterp, MaskFlags
from rasterio.io import DatasetReader, DatasetWriter
from xarray.core.utils import equivalent

import geosave.geodata.raster.attrs as attrs
from geosave import __path__ as package_paths
from geosave.errors import UnreadMaskWarning
from geosave.geodata.conventions import (
    BAND_DIMENSION,
    END_DATETIME,
    START_DATETIME,
    TIME_COORDINATE,
)
from geosave.geodata.raster.rules import dataset as dataset_rules
from geosave.geodata.raster.transform.packing import (
    VALIDITY_KEYS,
    prepare_for_storage,
    storage_dtype,
)
from geosave.geodata.raster.utils.palette import parse_color
from geosave.geodata.utils.datetime import parse_stem_dates

# The text GDAL writes in the TIFF datetime tag, whole seconds only.
GDAL_DATETIME_FORMAT = "%Y:%m:%d %H:%M:%S"

# ACDD attrs and the baseline TIFF tags GDAL writes them as, which any TIFF
# reader shows; other attrs go to GDAL's private metadata XML.
TIFF_TAGS = {
    "title": "TIFFTAG_DOCUMENTNAME",
    "summary": "TIFFTAG_IMAGEDESCRIPTION",
    "license": "TIFFTAG_COPYRIGHT",
    "institution": "TIFFTAG_ARTIST",
}

# The band tag naming the label a band had in its stack.
LABEL_TAG = "variable_name"


@dataclass(frozen=True)
class BandProperties:
    """Native properties of one indexed band, retained after its reader closes."""

    index: int
    tags: dict[str, str]
    description: str | None
    unit: str | None
    packing: attrs.CFPacking
    interpretation: ColorInterp


@dataclass(frozen=True)
class RasterProperties:
    """Grid, tags and band metadata needed to restore a Dataset."""

    tags: dict[str, str]
    bands: tuple[BandProperties, ...]
    geobox: GeoBox


@dataclass(frozen=True)
class ObservationTime:
    """One observation instant and optional coverage interval."""

    instant: np.datetime64 | None
    start: np.datetime64 | None = None
    end: np.datetime64 | None = None


# A Dataset as one band stack, and back


def dataset_to_band_stack(ds: xr.Dataset, *, tiff_tags: bool = False) -> xr.DataArray:
    """Stack one observation as the band array rioxarray writes.

    `ds.gs.to_array` keeps shared packing, flags and units on the stack.
    Band names and descriptive attributes become GDAL tags. Dask pixels
    stay lazy until rioxarray writes the stack.

    Args:
        ds: Raster with two spatial dimensions per band and at most one
            instant along `time`.
        tiff_tags: Write ACDD attrs as baseline TIFF tags.

    Returns:
        Array shaped `(band, y, x)`.

    Raises:
        ValueError: The raster has incompatible dimensions or dtypes,
            several missing codes or an unsupported storage representation.
        RasterValidationError: Variables differ in pixel meaning or encoding.

    Examples:
        >>> dataset_to_band_stack(ds).attrs["band_tags"]
        [{'variable_name': 'red'}, {'variable_name': 'nir'}]
    """
    if TIME_COORDINATE in ds.dims:
        if ds.sizes[TIME_COORDINATE] != 1:
            raise ValueError("one GeoTIFF holds one instant; select one observation")
        ds = ds.squeeze(TIME_COORDINATE)

    # Native stacking broadcasts dimensions and promotes mixed dtypes.
    spatial_dims = set(ds.gs.spatial_dims or ())
    for name, band in ds.data_vars.items():
        if set(band.dims) != spatial_dims:
            raise ValueError(
                f"GeoTIFF band {name!r} must span only the two spatial dimensions. "
                f"Got {band.dims}."
            )

    dataset_rules.same_encoding(ds)
    if len(set(ds.dtypes.values())) > 1:
        raise ValueError(
            "One GeoTIFF needs matching band dtypes. Prepare or split the bands."
        )

    raster = ds.gs.to_array()
    encoded = prepare_for_storage(raster)
    dtype = storage_dtype(encoded)
    if not check_dtype(dtype):
        raise ValueError(f"Unsupported GeoTIFF storage dtype {dtype}")

    unsigned = encoded.encoding.get("_Unsigned", encoded.attrs.get("_Unsigned"))
    if (dtype.kind, unsigned) in {("i", "true"), ("u", "false")}:
        raise ValueError(
            "GeoTIFF cannot represent the netCDF _Unsigned reinterpretation. "
            "Convert the pixels to their intended integer dtype before writing."
        )

    encode_nodata(encoded.attrs)
    encode_nodata(encoded.encoding)

    encoded.attrs = {
        **format_file_tags(encoded, tiff_tags=tiff_tags),
        "long_name": format_descriptions(raster),
        "band_tags": format_band_tags(raster),
    }

    # The selected grid determines both the file and its STAC projection.
    # Leave rioxarray one transform, without axes to infer it again from.
    ydim, xdim = ds.gs.spatial_dims
    encoded = encoded.drop_vars([ydim, xdim], errors="ignore")
    encoded.rio.write_transform(ds.gs.transform, inplace=True)
    encoded.rio.set_spatial_dims(x_dim=xdim, y_dim=ydim, inplace=True)

    return encoded


def band_stack_to_dataset(
    raster: xr.DataArray, properties: RasterProperties, *, filename: str
) -> xr.Dataset:
    """Split stored pixels by band label and restore each variable's metadata.

    Args:
        raster: Stored pixels shaped `(band, y, x)`, as rioxarray opens them.
        properties: The file's GDAL properties.
        filename: File name, whose date stands in for a missing time tag.

    Returns:
        Dataset of stored values, one variable per band.

    Raises:
        ValueError: Two bands carry the same `variable_name` tag, or a band
            tag would replace a coordinate.
    """
    labels = read_labels(properties)
    stack = raster.assign_coords({BAND_DIMENSION: labels})
    ds = stack.to_dataset(dim=BAND_DIMENSION)
    ds.attrs, shared_attrs = read_file_tags(properties.tags)

    # Splitting creates new variables. Setting their attributes directly
    # avoids rebuilding and aligning the Dataset once per band.
    reserved = set(stack.coords) | set(stack.dims)
    for label, band in zip(labels, properties.bands, strict=True):
        band_attrs = read_band_attrs(band, label)
        for name in reserved.intersection(band_attrs):
            raise ValueError(
                f"Band attribute {name!r} would replace a raster coordinate."
            )

        variable = ds[label]
        variable.attrs = {**shared_attrs, **band_attrs}
        variable.encoding = {"dtype": variable.dtype}

    ds = restore_display(ds, properties)
    ds = restore_observation(ds, read_observation(properties.tags, filename))

    return restore_grid(ds, properties.geobox)


def write_transform(dst: DatasetWriter, raster: xr.DataArray) -> None:
    """Keep the selected affine when rioxarray reduces it to axis scales.

    A quarter turn with unequal pixel sizes can have two zero diagonal
    entries. The off-diagonal entries carry the pixel sizes in that case.
    """
    transform = raster.odc.transform
    if transform is not None and dst.transform != transform:
        dst.transform = transform


def restore_grid(ds: xr.Dataset, geobox: GeoBox) -> xr.Dataset:
    """Use the file's affine grid before xarray selects any pixels.

    For a rotated grid ODC supplies 1-D pixel positions. They track the
    selected rows and columns even when GDAL's world coordinates are 2-D.
    """
    if geobox.crs is None:
        return ds

    # GDAL hands back WKT; a CRS with an authority code is named by it.
    if geobox.crs.epsg is not None:
        geobox = GeoBox(geobox.shape, geobox.affine, f"EPSG:{geobox.crs.epsg}")

    return ds.assign_coords(xr_coords(geobox, always_yx=True))


# Tags


def format_text(values: Mapping[str, Any]) -> dict[str, str]:
    """Spell attrs as the text a GDAL metadata tag holds.

    A collection is spelled as JSON, which attrs groups decode back.
    """
    text = {}
    for key, value in values.items():
        if isinstance(value, str):
            text[key] = value
        else:
            text[key] = orjson.dumps(value, option=orjson.OPT_SERIALIZE_NUMPY).decode()
    return text


def map_tiff_tags(root: Mapping[str, Any]) -> dict[str, Any]:
    """Move ACDD attrs onto the baseline TIFF tags `TIFF_TAGS` names."""
    from importlib.metadata import version

    mapped = dict(root)
    for key, tag in TIFF_TAGS.items():
        if key in mapped:
            mapped[tag] = mapped.pop(key)
    mapped["TIFFTAG_SOFTWARE"] = f"geosave {version('geosave')}"
    return mapped


def format_file_tags(raster: xr.DataArray, *, tiff_tags: bool) -> dict[str, Any]:
    """Spell a stack's attrs and observation coords as file tags.

    Keep GDAL's scale, offset and nodata numeric for rioxarray. CF validity
    bounds use JSON so a vector of limits reads back as two numbers.
    """
    root = {}
    native = {}
    for key, value in raster.attrs.items():
        if key in attrs.CFPacking.KEYS and key not in VALIDITY_KEYS:
            native[key] = value
        else:
            root[key] = value

    root.update(format_time_tags(raster))
    if tiff_tags:
        root = map_tiff_tags(root)

    return {**native, **format_text(root)}


def read_file_tags(tags: Mapping[str, str]) -> tuple[dict[str, str], dict[str, Any]]:
    """Separate Dataset attributes from the units and flags shared by all bands."""
    root = dict(tags)
    for key, tag in TIFF_TAGS.items():
        if tag in root and key not in root:
            root[key] = root.pop(tag)
    root.pop("TIFFTAG_SOFTWARE", None)

    flags = attrs.CFFlags.from_attrs(root)
    shared = flags.to_attrs() if flags is not None else {}
    if "units" in root:
        shared["units"] = root.pop("units")

    # Each band's native packing already includes the file-wide validity limits.
    for key in (*attrs.CFPacking.KEYS, *attrs.CFFlags.KEYS):
        root.pop(key, None)

    return root, shared


# Band labels, band coords and descriptions


def format_band_tags(raster: xr.DataArray) -> list[dict[str, str]]:
    """Map each band's name and descriptive coordinates to GDAL tags."""
    fields = {}
    for name, coord in raster.coords.items():
        if coord.dims == (BAND_DIMENSION,) and name not in (
            BAND_DIMENSION,
            "long_name",
        ):
            fields[str(name)] = coord.values

    tags = []
    for index, label in enumerate(raster[BAND_DIMENSION].values):
        band = {LABEL_TAG: str(label)}
        for name, values in fields.items():
            value = values[index]
            if value is None:
                continue

            if name == LABEL_TAG and value != str(label):
                raise ValueError(
                    f"Band {label!r} uses the reserved GeoTIFF tag {LABEL_TAG!r} "
                    f"to name a different variable {value!r}."
                )

            band[name] = value

        tags.append(format_text(band))

    return tags


def format_descriptions(raster: xr.DataArray) -> list[str]:
    """Describe each band by its `long_name` coord, else by its label."""
    labels = raster[BAND_DIMENSION].values
    if "long_name" not in raster.coords:
        return [str(label) for label in labels]

    descriptions = []
    for label, name in zip(labels, raster["long_name"].values, strict=True):
        descriptions.append(str(label if name is None else name))

    return descriptions


def read_labels(properties: RasterProperties) -> list[str]:
    """Label each band by its `variable_name` tag, else as `band_<index>`."""
    labels = [
        band.tags.get(LABEL_TAG) or f"band_{band.index}" for band in properties.bands
    ]
    if len(set(labels)) != len(labels):
        raise ValueError("one file names each band once; duplicate variable_name tags")

    return labels


def read_band_attrs(band: BandProperties, label: str) -> dict[str, Any]:
    """Restore a band's native packing, descriptive tags, name and unit."""
    stated = band.packing.to_attrs()
    for key, value in band.tags.items():
        if (
            key == LABEL_TAG
            or key in attrs.CFPacking.KEYS
            or key.startswith("STATISTICS_")
        ):
            continue
        stated[key] = value

    if band.description is not None and band.description != label:
        stated["long_name"] = band.description
    if band.unit is not None:
        stated["units"] = band.unit

    return stated


# Snapshot


def read_raster_properties(src: DatasetReader) -> RasterProperties:
    """Read the grid and metadata without loading pixels or retaining the file.

    Args:
        src: Open Rasterio reader.

    Returns:
        The properties, readable after the file has closed.

    Warns:
        UnreadMaskWarning: A band marks absent pixels in a mask band.
    """
    warn_unread_masks(src)
    tags = src.tags()
    limits = {key: tags[key] for key in VALIDITY_KEYS if key in tags}

    # Rasterio reads each of these properties for all bands at once.
    descriptions = src.descriptions
    units = src.units
    scales = src.scales
    offsets = src.offsets
    nodata = src.nodatavals
    dtypes = src.dtypes
    roles = src.colorinterp

    bands = []
    for position, index in enumerate(src.indexes):
        packing = attrs.CFPacking.model_validate(
            {
                **limits,
                "scale_factor": scales[position],
                "add_offset": offsets[position],
                "_FillValue": nodata[position],
            }
        )
        bands.append(
            BandProperties(
                index=index,
                tags=src.tags(index),
                description=descriptions[position],
                unit=units[position],
                packing=packing.for_dtype(np.dtype(dtypes[position])),
                interpretation=roles[position],
            )
        )

    return RasterProperties(tags=tags, bands=tuple(bands), geobox=GeoBox.from_rio(src))


def warn_unread_masks(src: DatasetReader) -> None:
    """Report dataset masks that the stored-value reader does not apply."""
    indexes = []
    for index, flags in zip(src.indexes, src.mask_flag_enums, strict=True):
        if MaskFlags.per_dataset in flags:
            indexes.append(index)
    if indexes:
        warnings.warn(
            f"bands {indexes} mark their absent pixels in a mask band, "
            f"which this reader does not read, so every pixel reads as present; "
            f"give them a fill value, or read the mask with rasterio",
            UnreadMaskWarning,
            skip_file_prefixes=tuple(package_paths),
        )


# Packing


def encode_nodata(fields: dict[str, Any]) -> None:
    """Express one GDAL nodata as the `_FillValue` rioxarray writes."""
    if "missing_value" not in fields:
        return

    missing = np.atleast_1d(fields.pop("missing_value"))
    if missing.size != 1 or (
        "_FillValue" in fields and not equivalent(fields["_FillValue"], missing[0])
    ):
        raise ValueError(
            "A GeoTIFF holds one nodata value. Map all missing pixels to one "
            "fill value before writing."
        )

    fields["_FillValue"] = missing[0]


# Units


def write_units(dst: DatasetWriter, raster: xr.DataArray) -> None:
    """Assign the stack's shared unit as each band's GDAL unit."""
    unit = raster.attrs.get("units")
    if unit is None:
        return
    for index in dst.indexes:
        dst.set_band_unit(index, unit)


# Class colour tables


def write_colormaps(dst: DatasetWriter, raster: xr.DataArray) -> None:
    """Write the stack's class colours as every band's colour table."""
    flags = raster.gs.flags
    if flags is None or flags.color_hints is None:
        return
    colormap = {}
    for value, colour in flags.color_map.items():
        colormap[int(value)] = (*parse_color(colour), 255)
    for index in dst.indexes:
        dst.write_colormap(index, colormap)


# RGB display


def restore_display(ds: xr.Dataset, properties: RasterProperties) -> xr.Dataset:
    """State the file's RGB roles as `Display`, unless its tags already do."""
    if attrs.Display.is_stated_in(ds.attrs):
        return ds
    display = read_display([str(name) for name in ds.data_vars], properties)
    if display is None:
        return ds
    return attrs.stamp_attrs(ds, display)


def write_colorinterp(dst: DatasetWriter, raster: xr.DataArray) -> None:
    """Assign the declared RGB channels; other bands keep GDAL's interpretation."""
    display = attrs.Display.from_attrs(raster.attrs)
    if display is None or display.rgb is None:
        return
    roles = dict(
        zip(
            display.rgb,
            (ColorInterp.red, ColorInterp.green, ColorInterp.blue),
            strict=True,
        )
    )
    interpretation = list(dst.colorinterp)
    for index, label in enumerate(raster[BAND_DIMENSION].values):
        if str(label) in roles:
            interpretation[index] = roles[str(label)]
    dst.colorinterp = interpretation


def read_display(
    labels: list[str], properties: RasterProperties
) -> attrs.Display | None:
    """Translate complete native RGB roles into band labels."""
    channels = {}
    for label, band in zip(labels, properties.bands, strict=True):
        channels[band.interpretation] = label
    rgb = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
    for channel in rgb:
        if channel not in channels:
            return None
    return attrs.Display(rgb=[channels[channel] for channel in rgb])


# Observation time


def format_time_tags(raster: xr.DataArray) -> dict[str, str]:
    """State the scalar time as `TIFFTAG_DATETIME` and its period as ACDD attrs.

    A TIFF has no coordinates. `TIFFTAG_DATETIME` holds whole seconds;
    `start_datetime` and `end_datetime` become ACDD `time_coverage_start` and
    `time_coverage_end`.

    Raises:
        ValueError: `time` is not a datetime, or is NaT.
    """
    tags = {}
    time = raster.coords.get(TIME_COORDINATE)
    if time is not None and time.ndim == 0:
        instant = time.values
        if not isinstance(instant, np.datetime64):
            raise ValueError(
                f"the time coordinate must be a datetime to be stored in a GeoTIFF, "
                f"got {type(instant).__name__}. Convert it with pd.to_datetime first"
            )
        if np.isnat(instant):
            raise ValueError("a GeoTIFF observation time cannot be NaT")

        stamp = instant.astype("datetime64[s]").item()
        tags["TIFFTAG_DATETIME"] = stamp.strftime(GDAL_DATETIME_FORMAT)

    if START_DATETIME not in raster.coords:
        return tags

    coverage = attrs.ACDD(
        time_coverage_start=np.datetime_as_string(
            raster[START_DATETIME].values.min(), unit="auto"
        ),
        time_coverage_end=np.datetime_as_string(
            raster[END_DATETIME].values.max(), unit="auto"
        ),
    )
    return {**tags, **coverage.to_attrs()}


def read_observation(tags: Mapping[str, str], filename: str) -> ObservationTime:
    """Read a TIFF instant or filename fallback and an optional ACDD interval."""
    instant = None
    if stamp := tags.get("TIFFTAG_DATETIME"):
        try:
            instant = np.datetime64(datetime.strptime(stamp, GDAL_DATETIME_FORMAT))  # noqa: DTZ007
        except ValueError:
            pass

    if instant is None:
        period = parse_stem_dates(PurePath(filename).stem)
        if period is not None:
            instant = np.datetime64(period[0])

    coverage = attrs.ACDD.from_attrs(tags)
    if (
        coverage is not None
        and coverage.time_coverage_start is not None
        and coverage.time_coverage_end is not None
    ):
        return ObservationTime(
            instant,
            np.datetime64(coverage.time_coverage_start, "ns"),
            np.datetime64(coverage.time_coverage_end, "ns"),
        )

    return ObservationTime(instant)


def restore_observation(ds: xr.Dataset, observation: ObservationTime) -> xr.Dataset:
    """Restore scalar time coordinates and consume their transport tags."""
    ds = ds.copy(deep=False)
    if observation.instant is not None:
        ds = ds.assign_coords({TIME_COORDINATE: observation.instant})
    if observation.start is not None and observation.end is not None:
        ds = ds.assign_coords(
            {START_DATETIME: observation.start, END_DATETIME: observation.end}
        )
    for key in ("TIFFTAG_DATETIME", "time_coverage_start", "time_coverage_end"):
        ds.attrs.pop(key, None)

    return ds
