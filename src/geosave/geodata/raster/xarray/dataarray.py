"""The `gs` xarray DataArray accessor."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Literal, Unpack, cast, overload

import cf_xarray  # noqa: F401  — registers the .cf accessor
import numpy as np
import odc.geo.xr  # noqa: F401  — registers the .odc accessor
import orjson
import pandas as pd
import rioxarray  # noqa: F401  — registers the .rio accessor
import xarray as xr

from geosave.errors import RasterValidationError
from geosave.geodata.conventions import (
    BAND_DIMENSION,
    DATETIME,
    END_DATETIME,
    FLAG_KEYS,
    PACKING_KEYS,
    START_DATETIME,
    TIME_COORDINATE,
)
from geosave.geodata.region.region import GeoRegion
from geosave.utils.timespan import Timespan

if TYPE_CHECKING:
    from odc.geo import CRS, SomeCRS, SomeResolution, SomeShape
    from odc.geo.geobox import GeoBox, GeoboxAnchor
    from odc.geo.geom import Geometry
    from geosave.typing import Resampling, WarpOptions
    from datetime import timedelta

    import holoviews as hv
    from dask.delayed import Delayed
    from upath import UPath

    from geosave.geodata.io.raster.netcdf import NetCDFWriteOptions
    from geosave.geodata.io.raster.rasterio import COGWriteOptions, GTiffWriteOptions
    from geosave.geodata.io.raster.zarr import ZarrWriteOptions
    from geosave.geodata.raster.torch.geotensor import GeoTensor
    from geosave.geodata.viz.explore.explorer import Explorer
    from numpy.typing import DTypeLike
    from pandas.core.resample import TimeGrouper

    from geosave.typing import (
        ColorMap,
        DataArray,
        Dataset,
        Freq,
        GeoDataFrame,
        Interpolation,
        Reducer,
        StorageOptions,
        URLPath,
    )

# CF's name for each reduction, written to `cell_methods`.
_CELL_METHODS = {
    "first": "point",
    "last": "point",
    "min": "minimum",
    "max": "maximum",
    "mean": "mean",
    "median": "median",
    "sum": "sum",
    "std": "standard_deviation",
    "var": "variance",
}


@xr.register_dataarray_accessor("gs")
class GSDataArrayAccessor:
    """Read and transform one raster DataArray.

    An array holds one band. Stacking bands with `scene.to_dataarray("band")`
    drops their metadata, which stays on the Dataset.

    Args:
        data: Single-band or multiband raster, optionally spanning several dates.

    Examples:
        >>> ds["ndvi"].gs.plot(cmap="YlGn")

        >>> ds["ndvi"].gs.long_name = "Vegetation index"
    """

    # Assigning a misspelled property raises instead of being lost.
    __slots__ = ("_data",)

    def __init__(self, data: DataArray) -> None:
        """Bind the xarray object.

        Args:
            data: DataArray to read through this accessor.
        """
        self._data = data

    def _set_attr(self, name: str, value: object) -> None:
        """Change one attribute in place, removing it for None."""
        if value is None:
            self._data.attrs.pop(name, None)
        else:
            self._data.attrs[name] = value

    @property
    def geobox(self) -> GeoBox:
        """Pixel grid as ODC reads it: shape, transform and CRS.

        ODC assumes evenly spaced coordinates.

        Raises:
            RasterValidationError: The raster has no spatial coordinates.
        """
        geobox = self._data.odc.geobox
        if geobox is None:
            raise RasterValidationError(
                f"No pixel grid on dimensions {self._data.dims}. Place the values "
                "on one with gs.wrap_raster(values, geobox).",
                variable=self._data.name,
            )
        return geobox

    @property
    def crs(self) -> CRS | None:
        """Coordinate reference system, or None when the raster has none."""
        return self._data.odc.crs

    @property
    def spatial_dims(self) -> tuple[str, str] | None:
        """Names of the vertical and horizontal dimensions, such as `("y", "x")`."""
        return self._data.odc.spatial_dims

    @property
    def region(self) -> GeoRegion:
        """Read this raster's grid footprint with its timespan.

        Returns:
            Region covering the grid and the selected observations.

        Raises:
            ValueError: The grid has no CRS.

        Examples:
            >>> ds["ndvi"].gs.region.format("{lat:.2f}N_{lon:.2f}E_{start:%Y%m%d}")
            '45.00N_13.00E_20250601'
        """
        return GeoRegion(self.geobox.extent, timespan=self.timespan)

    @property
    def timespan(self) -> Timespan | None:
        """Read the time the raster covers.

        A composite covers its periods, from the first `start_datetime` to the
        last `end_datetime` coordinate. Other rasters cover their `time` labels.

        Returns:
            The covered time, or None without dates or with an empty time axis.
            Reads no pixels.

        Examples:
            >>> june.gs.composite("MS", "median").gs.timespan == Timespan.parse("2025-06")
            True
        """
        coords = self._data.coords
        if TIME_COORDINATE not in coords or not coords[TIME_COORDINATE].size:
            return None

        # A selected observation has a scalar time.
        time = coords[TIME_COORDINATE]
        starts = np.atleast_1d(coords.get(START_DATETIME, time).values)
        ends = np.atleast_1d(coords.get(END_DATETIME, time).values)
        first = cast("pd.Timestamp", pd.Index(starts).min())
        last = cast("pd.Timestamp", pd.Index(ends).max())
        return Timespan(first.to_pydatetime(), last.to_pydatetime())

    def mask_and_scale(self, *, dtype: DTypeLike | None = None) -> DataArray:
        """Decode this band with `xr.decode_cf`, as the Dataset method does for a scene.

        Missing pixels become NaN, then the scale and offset apply. The packing
        moves from `attrs` to `encoding`. Decode before stacking:
        `scene.to_dataarray("band")` drops each band's packing.

        Args:
            dtype: Type of the decoded values, such as "float32" to halve the
                memory. None follows CF: the type of the scale and offset, which
                is float64 for Python numbers. Integers without a nodata code,
                scale or offset keep their type.

        Returns:
            DataArray of decoded values. Dask values stay lazy. A band that
            declares no nodata, scale or offset is returned unchanged.

        Examples:
            >>> red = scene["red"].gs.mask_and_scale()
        """
        # xr.decode_cf only takes a Dataset.
        dataset = cast("Dataset", self._data.to_dataset(name="_band"))
        decoded = dataset.gs.mask_and_scale(dtype=dtype)["_band"]
        return cast("DataArray", decoded.rename(self._data.name))

    def reproject(
        self,
        how: GeoBox | SomeCRS,
        *,
        resampling: Resampling = "nearest",
        dst_nodata: float | Literal["auto"] | None = "auto",
        dtype: DTypeLike | None = None,
        resolution: SomeResolution | Literal["auto", "fit", "same"] = "auto",
        shape: SomeShape | int | None = None,
        tight: bool = False,
        anchor: GeoboxAnchor = "default",
        tol: float = 0.01,
        round_resolution: bool | Callable[[float, str], float] | None = None,
        always_yx: bool = False,
        **options: Unpack[WarpOptions],
    ) -> DataArray:
        """Put the raster on another grid with `.odc.reproject`.

        Pass a GeoBox to match another raster exactly. Pass a CRS to let ODC lay a
        new grid over the raster. A 64 x 64 raster of 10 m pixels sent to
        `"EPSG:3857"` becomes:

            default              97 x 97 px   10 m    edges on multiples of 10 m
            resolution=20        49 x 49 px   20 m
            resolution="fit"     69 x 68 px   14.2 m  same ground size as the source
            shape=(50, 80)       50 x 80 px           stretched to that shape
            tight=True           97 x 96 px   10 m    starts at the raster's own edge
            anchor="center"      98 x 97 px   10 m    centres on multiples of 10 m

        `resampling` chooses the value of each new pixel. Here 4 is vegetation and 6
        is water, and four 10 m pixels become one 20 m pixel:

            source, 10 m       "average"          "mode"             "nearest"
            ┌───┬───┬───┬───┐  ┌───────┬───────┐  ┌───────┬───────┐  ┌───────┬───────┐
            │ 4 │ 4 │ 6 │ 6 │  │       │       │  │       │       │  │       │       │
            ├───┼───┼───┼───┤  │   4   │   6   │  │   4   │   6   │  │   4   │   6   │
            │ 4 │ 4 │ 6 │ 6 │  │       │       │  │       │       │  │       │       │
            ├───┼───┼───┼───┤  ├───────┼───────┤  ├───────┼───────┤  ├───────┼───────┤
            │ 4 │ 4 │ 6 │ 6 │  │       │       │  │       │       │  │       │       │
            ├───┼───┼───┼───┤  │  4.5  │   6   │  │   4   │   6   │  │   6   │   6   │
            │ 4 │ 6 │ 6 │ 6 │  │       │       │  │       │       │  │       │       │
            └───┴───┴───┴───┘  └───────┴───────┘  └───────┴───────┘  └───────┴───────┘
                               measurements       classes            copies one pixel

        "bilinear" and "cubic" blend neighbours when the pixels keep about their size.
        For much larger pixels, such as 10 m to 60 m, use "average" or "mode". The
        other methods read only a few source pixels.

        Args:
            how: Exact destination GeoBox, or a CRS from which ODC derives a grid.
            resampling: How to sample pixels. Class IDs only take "nearest" or
                "mode".
            dst_nodata: Value for pixels outside the source. By default the
                nodata code, NaN for floats, or 0 for integers without a code.
            dtype: Output dtype. None keeps the current one.
            resolution: Pixel size in units of the new CRS. "same" keeps the number,
                "fit" keeps the size on the ground, and "auto" picks "same" when
                both CRSs use the same unit and "fit" otherwise.
            shape: `(height, width)` in pixels, or about how many pixels the longer
                side gets. Replaces `resolution`.
            tight: Start at the raster's own edge instead of aligning the pixels.
            anchor: Align pixel "edge" (the default) or "center" with the CRS
                origin, or "floating" for no alignment.
            tol: Fraction of a pixel that may be left out at the edges.
            round_resolution: True rounds a pixel size computed by "fit" to whole
                units. A function `(resolution, units) -> resolution` rounds it
                your way.
            always_yx: Name the spatial dimensions `y`, `x` whatever the CRS.
            **options: `WarpOptions` for GDAL, such as `src_nodata=0`. A misspelled
                name is ignored without an error.

        `resolution`, `shape`, `tight`, `anchor`, `tol` and `round_resolution` only
        apply when `how` is a CRS.

        Returns:
            DataArray on the new grid. Dask values stay lazy.

        Raises:
            RasterValidationError: Class IDs would be averaged.

        Examples:
            >>> aligned = scene.red.gs.reproject(reference.gs.geobox, resampling="bilinear")
        """
        # Averaging IDs 4 and 6 would invent class 5. A mask keeps its labels' attrs.
        is_classes = self._data.cf.is_flag_variable and self._data.dtype != bool
        if is_classes and resampling not in ("nearest", "mode"):
            raise RasterValidationError(
                "To preserve class IDs, resample with 'nearest' or 'mode'.",
                variable=self._data.name,
            )

        # ODC would take the fill code for saving as the code of the current pixels.
        projected = self._data.drop_encoding().odc.reproject(
            how,
            resampling=resampling,
            dst_nodata=dst_nodata,
            dtype=dtype,
            resolution=resolution,
            shape=shape,
            tight=tight,
            anchor=anchor,
            tol=tol,
            round_resolution=round_resolution,
            always_yx=always_yx,
            **options,
        )
        # ODC names a lazy result after its Dask task.
        return cast("DataArray", projected.rename(self._data.name))

    def crop(
        self, geometry: Geometry, *, apply_mask: bool = True, all_touched: bool = True
    ) -> DataArray:
        """Cut out the window around a geometry with `.odc.crop`.

        `all_touched` decides about pixels on the outline. A triangle keeps:

            all_touched=True    all_touched=False
            ■ · · · · ·         · · · · · ·
            ■ ■ · · · ·         ■ · · · · ·
            ■ ■ ■ · · ·         ■ ■ · · · ·
            ■ ■ ■ ■ · ·         ■ ■ ■ · · ·
            ■ ■ ■ ■ ■ ·         ■ ■ ■ ■ · ·
            ■ ■ ■ ■ ■ ■         ■ ■ ■ ■ ■ ·

        Args:
            geometry: Area to keep, in any CRS, such as `region.extent`.
            apply_mask: Set pixels outside the geometry to NaN, which turns
                integers into floats. False keeps the whole window unchanged.
            all_touched: Keep every pixel the outline touches. False keeps the
                pixels whose centre is inside, and may keep none of a very small
                shape.

        Returns:
            DataArray on the part of the grid the geometry covers.

        Examples:
            >>> field = ndvi.gs.crop(region.extent)
        """
        window = self._data.odc.crop(
            geometry, apply_mask=apply_mask, all_touched=all_touched
        )
        return cast("DataArray", window)

    def composite(
        self,
        freq: Freq,
        method: Reducer,
        *,
        dim: str = "time",
        interpolation: Interpolation | None = None,
        min_count: int | None = None,
        closed: Literal["left", "right"] | None = None,
        label: Literal["left", "right"] | None = None,
        origin: str | datetime = "start_day",
        offset: str | timedelta | None = None,
    ) -> DataArray:
        """Reduce decoded observations into calendar intervals.

        Args:
            freq: Pandas interval, such as `"MS"` for monthly groups.
            method: Reduction for each group. First and last select a common
                observation across stacked bands at each location.
            dim: Datetime dimension to group, in chronological order.
            interpolation: Optional interpolation for gaps between groups.
            min_count: Minimum valid observations required for a sum.
            closed: Interval edge to include.
            label: Interval edge to use as the date.
            origin: Anchor for fixed-length intervals.
            offset: Shift applied to the anchor.

        Returns:
            DataArray with interval labels and their start and end dates.

        Raises:
            RasterValidationError: The values are packed, or class IDs would be averaged.

        Examples:
            >>> greenest = ndvi.gs.composite("MS", "max")
        """
        array = self._data
        # The nodata code would count as a measurement.
        if any(array.attrs.get(key) is not None for key in PACKING_KEYS):
            raise RasterValidationError(
                "The values are packed. Decode them first with .gs.mask_and_scale().",
                variable=array.name,
            )

        is_classes = array.cf.is_flag_variable and array.dtype != bool
        selects = method in ("first", "last")
        if is_classes and (not selects or interpolation == "linear"):
            raise RasterValidationError(
                "To preserve class IDs, select 'first' or 'last' and use only "
                "'nearest' for interpolation.",
                variable=array.name,
            )

        # Take every stacked band from the same date. Integers have no NaN.
        if selects and BAND_DIMENSION in array.dims and array.dtype.kind == "f":
            array = array.where(array.notnull().all(BAND_DIMENSION))

        grouped = array.resample(
            {dim: freq}, closed=closed, label=label, origin=origin, offset=offset
        )
        options = {} if min_count is None else {"min_count": min_count}
        result = getattr(grouped, method)(keep_attrs=True, **options)

        if interpolation is not None:
            # Dask interpolates only within one chunk.
            if result.chunks:
                result = result.chunk({dim: -1})
            result = result.interpolate_na(dim, method=interpolation)

        steps = f"{self.cell_methods or ''} {dim}: {_CELL_METHODS[method]}"
        result.gs.cell_methods = steps.strip()
        if method == "var":
            result.gs.units = None

        # Labelling the same intervals on either side gives both of their edges.
        dates = array.indexes[dim].to_series()
        edges = {}
        for side in ("left", "right"):
            intervals = dates.resample(
                freq, closed=closed, label=side, origin=origin, offset=offset
            )
            edges[side] = pd.DatetimeIndex(intervals.size().index)

        # pandas counts the whole last day of "W", "ME", "QE" and "YE" intervals.
        default = cast("TimeGrouper", pd.Grouper(freq=freq))
        if default.closed == "right" and closed != "left":
            for side in edges:
                edges[side] += pd.Timedelta(days=1)

        # A period includes its end, so it stops just before the next one starts.
        ends = edges["right"] - pd.Timedelta(microseconds=1)

        return cast(
            "DataArray",
            result.assign_coords(
                {
                    START_DATETIME: (dim, edges["left"]),
                    END_DATETIME: (dim, ends),
                }
            ),
        )

    # Metadata properties read and change the xarray object's attrs directly.
    # Assigning None removes the attribute.

    @property
    def long_name(self) -> str | None:
        """Human-readable name, such as `"Red reflectance"`."""
        return self._data.attrs.get("long_name")

    @long_name.setter
    def long_name(self, value: str | None) -> None:
        self._set_attr("long_name", value)

    @property
    def units(self) -> str | None:
        """Unit of measurement, such as `"1"` or `"m"`."""
        return self._data.attrs.get("units")

    @units.setter
    def units(self, value: str | None) -> None:
        self._set_attr("units", value)

    @property
    def common_name(self) -> str | None:
        """Band name shared across sensors, such as `"red"` or `"nir"`."""
        return self._data.attrs.get("common_name")

    @common_name.setter
    def common_name(self, value: str | None) -> None:
        self._set_attr("common_name", value)

    @property
    def center_wavelength(self) -> float | None:
        """Centre wavelength in micrometres."""
        return self._data.attrs.get("center_wavelength")

    @center_wavelength.setter
    def center_wavelength(self, value: float | None) -> None:
        self._set_attr("center_wavelength", value)

    @property
    def full_width_half_max(self) -> float | None:
        """Width at half the peak spectral response in micrometres."""
        return self._data.attrs.get("full_width_half_max")

    @full_width_half_max.setter
    def full_width_half_max(self, value: float | None) -> None:
        self._set_attr("full_width_half_max", value)

    @property
    def cell_methods(self) -> str | None:
        """How the values were aggregated, such as `"time: median"`, as CF names it.

        Repeated steps are listed in the order they were applied.
        """
        return self._data.attrs.get("cell_methods")

    @cell_methods.setter
    def cell_methods(self, value: str | None) -> None:
        self._set_attr("cell_methods", value)

    @property
    def nodata(self) -> float | int | None:
        """Code that marks missing pixels in the current values.

        Decoded values mark them with NaN and have no code. To choose the code
        for saving them, set `band.encoding["_FillValue"]`. A boolean mask has
        no value to spare for a code.

        Raises:
            OverflowError: The assigned code is outside the range of the pixel dtype.
            ValueError: NaN is assigned to integer pixels.

        Examples:
            >>> scene.red.gs.nodata = 0
        """
        # xarray keeps the attrs of `labels` on the mask `labels == 1`.
        if self._data.dtype == bool:
            return None

        code = self._data.attrs.get("_FillValue")
        return self._data.attrs.get("nodata") if code is None else code

    @nodata.setter
    def nodata(self, value: float | int | None) -> None:
        # xarray, ODC and rioxarray all read CF's `_FillValue`. ODC's `nodata` would
        # stay behind after decoding.
        self._data.attrs.pop("nodata", None)
        if value is not None:
            # NumPy wraps its own integers silently, so np.int64(300) would become 44.
            value = self._data.dtype.type(np.asarray(value).item())
        self._set_attr("_FillValue", value)

    @property
    def class_map(self) -> dict[int, str] | None:
        """Class name by ID, or None when the band has no classes.

        Stored as CF flags. Bit masks are not classes. Assigning replaces the
        whole legend, including colours. Select a class with `band.cf == "water"`.

        Raises:
            OverflowError: An assigned ID is outside the range of the pixel dtype.
            ValueError: An assigned ID does not fit the pixel dtype exactly, or a
                name is not a single word.

        Examples:
            >>> labels.gs.class_map = {0: "water", 1: "trees"}
        """
        attrs = self._data.attrs
        if "flag_values" not in attrs or "flag_masks" in attrs:
            return None

        # xarray keeps the legend of `labels` on the mask `labels == 2`, where True
        # would read as class 1.
        if self._data.dtype == bool and np.asarray(attrs["flag_values"]).dtype != bool:
            return None

        # NetCDF returns the ID of a single class as a scalar.
        class_ids = np.atleast_1d(attrs["flag_values"]).tolist()
        return dict(zip(class_ids, attrs["flag_meanings"].split(), strict=True))

    @class_map.setter
    def class_map(self, value: Mapping[int, str] | None) -> None:
        attrs = self._data.attrs
        if value is None:
            for key in FLAG_KEYS:
                attrs.pop(key, None)
            return

        class_ids = sorted(value)
        names = [value[class_id] for class_id in class_ids]
        if not names or any(name.split() != [name] for name in names):
            raise ValueError(f"Name each class with a single word, got {names}")

        # NumPy wraps its own integers silently, so np.int64(300) would become 44.
        flag_values = np.array(class_ids, dtype=self._data.dtype)
        if flag_values.tolist() != class_ids:
            raise ValueError(f"Class IDs {class_ids} do not fit {self._data.dtype}")

        self.class_map = None
        attrs["flag_values"] = flag_values
        attrs["flag_meanings"] = " ".join(names)

    @property
    def color_map(self) -> dict[int, str] | None:
        """Class colour as `#RRGGBB` by ID, or None when none is declared.

        Assign hex text or RGB triples after `class_map`. Classes left out get
        a colour when drawn.

        Raises:
            ValueError: A colour is invalid or its ID is not in `class_map`.

        Examples:
            >>> labels.gs.color_map = {0: "#0000FF", 1: (0, 128, 0)}
        """
        class_map = self.class_map
        hints = self._data.attrs.get("color_hints")
        if class_map is None or hints is None:
            return None

        colors = zip(class_map, orjson.loads(hints), strict=True)
        return {class_id: f"#{hint}" for class_id, hint in colors if hint is not None}

    @color_map.setter
    def color_map(self, value: ColorMap | None) -> None:
        if value is None:
            self._data.attrs.pop("color_hints", None)
            return

        class_map = self.class_map or {}
        unknown = value.keys() - class_map.keys()
        if unknown:
            raise ValueError(f"Colours for unknown class IDs: {sorted(unknown)}")

        hints: list[str | None] = [None] * len(class_map)
        for position, class_id in enumerate(class_map):
            if class_id not in value:
                continue
            color = value[class_id]
            if isinstance(color, str):
                rgb = bytes.fromhex(color.removeprefix("#"))
            else:
                rgb = bytes(list(color))
            if len(rgb) != 3:
                raise ValueError(f"Expected #RRGGBB or three channels, got {color!r}")
            hints[position] = rgb.hex().upper()

        self._data.attrs["color_hints"] = orjson.dumps(hints).decode()

    def write_legend(
        self, class_map: Mapping[int, str], color_map: ColorMap | None = None
    ) -> DataArray:
        """Name and colour the classes on a copy that shares the pixels.

        Assign `class_map` and `color_map` to change this band in place.

        Args:
            class_map: Class name by ID, replacing the whole legend.
            color_map: Class colour by ID, as hex text or RGB triples. Classes
                left out get a colour when drawn.

        Returns:
            DataArray with the new legend. The original keeps its own.

        Raises:
            OverflowError: An ID is outside the range of the pixel dtype.
            ValueError: An ID does not fit the pixel dtype exactly, a name is not
                a single word, or a colour is invalid or has no class.

        Examples:
            >>> target = labels.gs.remap({1: 0, 2: 1}).gs.write_legend(
            ...     {0: "water", 1: "trees"}, {0: "#0000FF", 1: "#008000"}
            ... )
        """
        band = self._data.copy(deep=False)
        band.gs.class_map = class_map
        band.gs.color_map = color_map
        return band

    @staticmethod
    def _remap_block(
        values: np.ndarray, *, old_ids: np.ndarray, new_ids: np.ndarray
    ) -> np.ndarray:
        """Look up the new IDs of one block. DataLoader workers pickle this function."""
        positions = np.searchsorted(old_ids, values).clip(max=len(old_ids) - 1)
        listed = old_ids[positions] == values
        if not listed.all():
            unlisted = np.unique(values[~listed]).tolist()
            raise ValueError(f"Class IDs {unlisted} are not in the mapping")

        return new_ids[positions]

    def remap(self, mapping: Mapping[int, int]) -> DataArray:
        """Replace class IDs and remove the old legend, nodata and packing.

        Args:
            mapping: New ID for each original pixel value, including the
                nodata code when pixels hold it.

        Returns:
            An array with the new IDs and the original dimensions and dtype.
            Dask arrays stay lazy.

        Raises:
            ValueError: A pixel holds an ID missing from the mapping. Dask
                arrays raise it when computed.

        Examples:
            >>> target = labels.gs.remap({0: 255, 1: 0, 2: 1, 3: 1})
            >>> target = target.gs.write_legend({0: "water", 1: "land"})
            >>> target.gs.nodata = 255
        """
        old_ids = np.array(sorted(mapping))
        new_ids = np.array(
            [mapping[class_id] for class_id in old_ids], dtype=self._data.dtype
        )
        remapped = xr.apply_ufunc(
            self._remap_block,
            self._data,
            kwargs={"old_ids": old_ids, "new_ids": new_ids},
            dask="parallelized",
            output_dtypes=[self._data.dtype],
            keep_attrs=True,
        )

        # The legend, nodata and packing describe the old IDs.
        for key in (*FLAG_KEYS, *PACKING_KEYS):
            remapped.attrs.pop(key, None)
        return cast("DataArray", remapped)

    def to_tensor(self) -> GeoTensor:
        """Read one GeoTensor with time first when present and the grid last.

        Stack the bands of a scene first, in the order the model expects.

        Band names, attributes and other coordinates stay on the DataArray.
        Convert the pixel dtype with `.float()` or `.to(torch.bfloat16)`.

        Returns:
            An unbatched GeoTensor with the array's pixels, grid and dates.

        Examples:
            >>> image = scene[["red", "nir"]].to_dataarray("band").gs.to_tensor()
        """
        from geosave.geodata.raster.torch.geotensor import GeoTensor

        return GeoTensor.from_dataarray(self._data)

    @overload
    def to_cog(
        self,
        path: URLPath,
        *,
        compute: Literal[True] = True,
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        tiff_tags: bool = False,
        **options: Unpack[COGWriteOptions],
    ) -> UPath: ...

    @overload
    def to_cog(
        self,
        path: URLPath,
        *,
        compute: Literal[False],
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        tiff_tags: bool = False,
        **options: Unpack[COGWriteOptions],
    ) -> Delayed: ...

    def to_cog(
        self,
        path: URLPath,
        *,
        compute: bool = True,
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        tiff_tags: bool = False,
        **options: Unpack[COGWriteOptions],
    ) -> UPath | Delayed:
        """Write one observation as a Cloud Optimized GeoTIFF.

        The array's name or band labels become GDAL band descriptions.
        An unnamed single band uses `"data"`. Before storing missing values
        as integers, set a fill code with `band.encoding["_FillValue"]`.
        Otherwise a missing pixel can become a valid integer during casting.

        Args:
            path: Local path or URL ending in `.tif` or `.tiff`.
            compute: Set to False to defer the write.
            overwrite: Replace an existing file.
            storage_options: Filesystem options for the destination.
            tiff_tags: Write ACDD attributes as baseline TIFF tags.
            **options: GDAL creation options for the COG driver.

        Returns:
            The destination path or a delayed write that returns the path.

        Examples:
            >>> image.gs.to_cog("image.tif")
        """
        from geosave.geodata.io.raster.rasterio import write_cog

        if BAND_DIMENSION in self._data.dims:
            tiff_bands = self._data.to_dataset(BAND_DIMENSION)
        else:
            tiff_bands = self._data.to_dataset(name=self._data.name or "data")

        return write_cog(
            tiff_bands,
            path,
            compute=compute,
            overwrite=overwrite,
            storage_options=storage_options,
            tiff_tags=tiff_tags,
            **options,
        )

    @overload
    def to_geotiff(
        self,
        path: URLPath,
        *,
        compute: Literal[True] = True,
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        tiff_tags: bool = False,
        **options: Unpack[GTiffWriteOptions],
    ) -> UPath: ...

    @overload
    def to_geotiff(
        self,
        path: URLPath,
        *,
        compute: Literal[False],
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        tiff_tags: bool = False,
        **options: Unpack[GTiffWriteOptions],
    ) -> Delayed: ...

    def to_geotiff(
        self,
        path: URLPath,
        *,
        compute: bool = True,
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        tiff_tags: bool = False,
        **options: Unpack[GTiffWriteOptions],
    ) -> UPath | Delayed:
        """Write one observation as a GeoTIFF.

        The array's name or band labels become GDAL band descriptions.
        An unnamed single band uses `"data"`. Before storing missing values
        as integers, set a fill code with `band.encoding["_FillValue"]`.
        Otherwise a missing pixel can become a valid integer during casting.

        Args:
            path: Local path or URL ending in `.tif` or `.tiff`.
            compute: Set to False to defer the write.
            overwrite: Replace an existing file.
            storage_options: Filesystem options for the destination.
            tiff_tags: Write ACDD attributes as baseline TIFF tags.
            **options: GDAL creation options for the GTiff driver.

        Returns:
            The destination path or a delayed write that returns the path.

        Examples:
            >>> image.gs.to_geotiff("image.tif")
        """
        from geosave.geodata.io.raster.rasterio import write_geotiff

        if BAND_DIMENSION in self._data.dims:
            tiff_bands = self._data.to_dataset(BAND_DIMENSION)
        else:
            tiff_bands = self._data.to_dataset(name=self._data.name or "data")

        return write_geotiff(
            tiff_bands,
            path,
            compute=compute,
            overwrite=overwrite,
            storage_options=storage_options,
            tiff_tags=tiff_tags,
            **options,
        )

    @overload
    def to_zarr(
        self,
        path: URLPath,
        *,
        dim: str | None = None,
        compute: Literal[True] = True,
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        **write_options: Unpack[ZarrWriteOptions],
    ) -> UPath: ...

    @overload
    def to_zarr(
        self,
        path: URLPath,
        *,
        dim: str | None = None,
        compute: Literal[False],
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        **write_options: Unpack[ZarrWriteOptions],
    ) -> Delayed: ...

    def to_zarr(
        self,
        path: URLPath,
        *,
        dim: str | None = None,
        compute: bool = True,
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        **write_options: Unpack[ZarrWriteOptions],
    ) -> UPath | Delayed:
        """Write this array to a Zarr store, including every date.

        Args:
            path: The store, ending in .zarr.
            dim: Dimension to split into one variable per label, as in native
                `to_dataset(dim=...)`. None writes a named array as one variable.
            compute: False returns one native `dask.Delayed`; computing it
                writes the store and returns its path.
            overwrite: Replace an existing store.
            storage_options: Filesystem options merged into the destination UPath.
            **write_options: Supported xarray Zarr write options.

        Returns:
            Path of the store written, or one delayed result.

        Raises:
            ValueError: The destination does not end in .zarr.
            KeyError: An encoding key does not match a variable in the file.
            FileExistsError: The store exists and overwrite is false.

        Examples:
            >>> ds["red"].gs.to_zarr("red.zarr")
        """
        from geosave.geodata.io.raster import zarr

        dataset = self._data.to_dataset() if dim is None else self._data.to_dataset(dim)
        return zarr.write_zarr(
            dataset,
            path,
            compute=compute,
            overwrite=overwrite,
            storage_options=storage_options,
            **write_options,
        )

    @overload
    def to_netcdf(
        self,
        path: URLPath,
        *,
        dim: str | None = None,
        compute: Literal[True] = True,
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        **write_options: Unpack[NetCDFWriteOptions],
    ) -> UPath: ...

    @overload
    def to_netcdf(
        self,
        path: URLPath,
        *,
        dim: str | None = None,
        compute: Literal[False],
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        **write_options: Unpack[NetCDFWriteOptions],
    ) -> Delayed: ...

    def to_netcdf(
        self,
        path: URLPath,
        *,
        dim: str | None = None,
        compute: bool = True,
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        **write_options: Unpack[NetCDFWriteOptions],
    ) -> UPath | Delayed:
        """Write this array to a netCDF file, including every date.

        Args:
            path: The file, ending in .nc, .nc4 or .cdf.
            dim: Dimension to split into one variable per label, as in native
                `to_dataset(dim=...)`. None writes a named array as one variable.
            compute: False returns one native `dask.Delayed`; computing it
                writes the file and returns its path.
            overwrite: Replace an existing file.
            storage_options: Filesystem options merged into the destination UPath.
            **write_options: Supported xarray netCDF write options.

        Returns:
            Path of the file written, or one delayed result.

        Raises:
            ValueError: The destination does not end in a netCDF suffix.
            KeyError: An encoding key does not match a variable in the file.
            FileExistsError: The file exists and overwrite is false.

        Examples:
            >>> ds["red"].gs.to_netcdf("red.nc")
        """
        from geosave.geodata.io.raster import netcdf

        dataset = self._data.to_dataset() if dim is None else self._data.to_dataset(dim)
        return netcdf.write_netcdf(
            dataset,
            path,
            compute=compute,
            overwrite=overwrite,
            storage_options=storage_options,
            **write_options,
        )

    def vectorize(
        self,
        *,
        value_name: str = "value",
        connectivity: Literal[4, 8] = 4,
    ) -> GeoDataFrame:
        """Read a two-dimensional band and trace regions of equal value.

        Args:
            value_name: Column for the pixel values.
            connectivity: Four edge neighbours or all eight neighbours.

        Returns:
            Polygons with values, class names and acquisition time when available.
            Missing pixels have no polygon.

        Raises:
            ValueError: The band has more dimensions than its grid, or
                `value_name` repeats another column.

        Examples:
            >>> patches = land_cover.gs.vectorize(value_name="class_id")

            Trace only some pixels:

            >>> kept = land_cover.where(land_cover < 3, land_cover.gs.nodata)
            >>> patches = kept.gs.vectorize(value_name="class_id")
        """
        import geopandas as gpd
        from rasterio.features import shapes
        from shapely.geometry import shape

        geobox = self.geobox
        band = self._data.transpose(*cast("tuple[str, str]", self.spatial_dims))
        pixels = band.values
        valid = np.isfinite(pixels)
        if self.nodata is not None:
            valid &= pixels != self.nodata

        # GDAL has no boolean pixels.
        if pixels.dtype == bool:
            pixels = pixels.astype("uint8")

        polygons = []
        values = []
        for polygon, value in shapes(
            pixels,
            mask=valid,
            transform=geobox.transform,
            connectivity=connectivity,
        ):
            polygons.append(shape(polygon))
            values.append(value)

        # Diagonal neighbours can trace a self-touching ring.
        geometry = gpd.GeoSeries(polygons, crs=geobox.crs).make_valid()
        regions = gpd.GeoDataFrame(geometry=geometry)

        # Inserting refuses a name that is already a column.
        regions.insert(0, value_name, np.array(values, dtype=band.dtype))
        class_map = self.class_map
        if class_map is not None:
            names = np.array([class_map.get(value) for value in values], dtype=object)
            regions.insert(len(regions.columns), "class_name", names)
        if TIME_COORDINATE in band.coords:
            times = np.repeat(band[TIME_COORDINATE].values, len(regions))
            regions.insert(len(regions.columns), DATETIME, times)
        return cast("GeoDataFrame", regions)

    def explore(
        self,
        *,
        basemap: str | None = None,
        height: float = 1.0,
        cmap: str | None = None,
        alpha: float = 0.8,
    ) -> Explorer:
        """Open this band on a web map with a sidebar to explore it.

        A band with several dates shows one at a time, chosen in the sidebar.

        Args:
            basemap: Basemap under the layers, as `viz.explore.page.map.BASEMAPS` names it.
                None uses the light basemap.
            height: Fraction of notebook output height (0 to 1, default 1) or pixels.
            cmap: Colormap, unless the band lists classes.
            alpha: Opacity of this band over the basemap.

        Returns:
            Explorer for notebook display or sharing with `.serve()`.

        Examples:
            >>> explorer = ds["label"].gs.explore()
            >>> explorer.serve()
        """
        from geosave.geodata.viz.explore.explorer import Explorer
        from geosave.geodata.viz.explore.layers.raster import RasterLayer

        layer = RasterLayer(self._data, cmap=cmap, alpha=alpha)
        return Explorer(layers=[layer], basemap=basemap, height=height)

    def plot(
        self,
        *,
        cmap: str | Sequence[str] | None = None,
        clim: tuple[float, float] | None = None,
        nodata_color: str = "black",
        cols: int = 4,
        title: str | None = None,
        xlabel: str | None = None,
        show_location: bool = True,
    ) -> hv.Element | hv.Layout:
        """Draw this band through a colormap, or its classes in their colours.

        Draws the values as they stand, so decode a packed band first. A band
        listing classes in `.gs.class_map` draws each class in its colour, named in
        a shared legend to the figure's right. Repeated names and colours
        appear once.

        Args:
            cmap: Colormap. Refused for a band listing classes, whose palette
                is `.gs.color_map`.
            clim: Colour limits. Refused for a band listing classes.
            nodata_color: Colour name or hex code for declared nodata pixels
                and their legend entry in a class map. Defaults to black.
            cols: Columns a `time` axis lays panels into. Ignored otherwise.
            title: Panel title above the axes. None suppresses automatic
                titles.
            xlabel: Caption below the timestamp. Any string replaces the
                automatic location caption and skips the lookup.
            show_location: Show the WGS84 centroid and, when available,
                its place name from OpenStreetMap Nominatim. Set to False
                to skip the lookup and hide the location.

        Returns:
            Image, or RGB with a legend for classes, over this band's grid; or
            a Layout of one panel per `time` value, `cols` wide.

        Raises:
            ValueError: The band carries no locatable grid, `cmap` or `clim`
                is given for a band listing classes, or its attrs contradict
                each other.

        Examples:
            >>> ds["ndvi"].gs.plot(cmap="YlGn")
            >>> ds["ndvi"].gs.plot(cols=6)  # one panel per bucket
        """
        from geosave.geodata.viz.plot.raster import draw_raster

        name = str(self._data.name) if self._data.name is not None else "value"
        return draw_raster(
            self._data.to_dataset(name=name),
            name,
            cmap=cmap,
            clim=clim,
            nodata_color=nodata_color,
            cols=cols,
            title=title,
            xlabel=xlabel,
            show_location=show_location,
        )
