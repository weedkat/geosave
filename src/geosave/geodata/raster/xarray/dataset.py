"""Read raster Datasets through the `gs` Dataset accessor.

Georeferencing is odc-geo's: the structure ODC produces is the structure
the accessor reads. CF axis attrs are written only into netCDF and Zarr files.

Examples:
    A raster without spatial coordinates has no grid, so `png.gs.geobox`
    raises an error. With pixel coordinates it can have a grid even when its
    CRS is unknown. Both cases allow variable access.

    >>> png
    <xarray.Dataset> Size: 262kB
    Dimensions:  (y: 512, x: 512)
    Dimensions without coordinates: y, x
    Data variables:
        band     (y, x) uint8 ...

    A georeferenced one carries `spatial_ref`, which odc reads a GeoBox off:

    >>> opened
    <xarray.Dataset> Size: 2MB
    Dimensions:      (time: 2, y: 512, x: 512)
    Coordinates:
      * time         (time) datetime64[ns] 2025-06-01 2025-06-11
      * y            (y) float64 5.0051e+06 5.0051e+06 ... 5.0000e+06
      * x            (x) float64 3.0000e+05 3.0000e+05 ... 3.0511e+05
        spatial_ref  int32 32633
    Data variables:
        red          (time, y, x) uint16 ...
    >>> opened.y.attrs
    {'units': 'metre', 'resolution': -10.0, 'crs': 'EPSG:32633'}

    Geographic grids are named as ODC names them:

    >>> wgs84.red.dims
    ('latitude', 'longitude')
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal, Unpack, cast, overload

import cf_xarray  # noqa: F401  — registers the .cf accessor
import numpy as np
import odc.geo.xr  # noqa: F401  — registers the .odc accessor
import pandas as pd
import xarray as xr

from geosave.errors import RasterValidationError
from geosave.geodata.conventions import END_DATETIME, START_DATETIME, TIME_COORDINATE
from geosave.geodata.region.region import GeoRegion
from geosave.utils.timespan import Timespan


if TYPE_CHECKING:
    from odc.geo import CRS, SomeCRS, SomeResolution, SomeShape
    from odc.geo.geobox import GeoBox, GeoboxAnchor
    from odc.geo.geom import Geometry
    from numpy.typing import DTypeLike
    from geosave.typing import Resampling, WarpOptions
    from collections.abc import Callable, Hashable, Sequence
    from datetime import datetime, timedelta

    import holoviews as hv
    from dask.delayed import Delayed
    from upath import UPath

    from geosave.geodata.io.raster.netcdf import NetCDFWriteOptions
    from geosave.geodata.io.raster.rasterio import COGWriteOptions, GTiffWriteOptions
    from geosave.geodata.io.raster.zarr import ZarrWriteOptions
    from geosave.geodata.viz.explore.explorer import Explorer
    from geosave.typing import (
        Dataset,
        Freq,
        Interpolation,
        Reducer,
        StorageOptions,
        URLPath,
    )


@xr.register_dataset_accessor("gs")
class GSDatasetAccessor:
    """Read and transform one raster Dataset.

    The spatial variables are bands on the same grid. Other data variables, such
    as `cloud_cover(time)`, describe the observations.

    Args:
        data: Dataset holding one raster.

    Examples:
        >>> ds = stac.load_dataset(items, geobox=grid)
        >>> ds.gs.geobox.shape
        (512, 512)
    """

    # Assigning a misspelled property raises instead of being lost.
    __slots__ = ("_data",)

    def __init__(self, data: Dataset) -> None:
        """Bind the xarray object.

        Args:
            data: Dataset to read through this accessor.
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
                f"No pixel grid on dimensions {tuple(self._data.dims)}. Place the "
                "values on one with gs.wrap_raster(values, geobox)."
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
    def spatial_vars(self) -> tuple[Hashable, ...]:
        """Names of the data variables on the pixel grid, in Dataset order.

        Examples:
            >>> scene.gs.spatial_vars
            ('red', 'nir', 'dem')
        """
        return tuple(
            name
            for name, variable in self._data.data_vars.items()
            if variable.odc.spatial_dims is not None
        )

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

    def reproject(
        self,
        how: GeoBox | SomeCRS,
        *,
        resampling: Resampling | Mapping[str, Resampling] = "nearest",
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
    ) -> Dataset:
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

        A string applies to every measurement. Class bands follow it for "mode" and
        otherwise stay on "nearest". A mapping names the method by band:

            "bilinear"                          red, nir: bilinear   SCL: nearest
            {"*": "bilinear", "SCL": "mode"}    red, nir: bilinear   SCL: mode

        Args:
            how: Exact destination GeoBox, or a CRS from which ODC derives a grid.
            resampling: How to sample pixels, for every band or by band name,
                with "*" for the others. Bands of class IDs only take "nearest"
                or "mode".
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
            Dataset on the new grid. Dask values stay lazy.

        Raises:
            KeyError: `resampling` names something that is not a band.
            RasterValidationError: A method named for class IDs would average them.

        Examples:
            >>> aligned = scene.gs.reproject(reference.gs.geobox, resampling="bilinear")

            >>> aligned = scene.gs.reproject(
            ...     reference.gs.geobox, resampling={"*": "bilinear", "SCL": "mode"}
            ... )
        """
        named: dict[Hashable, Resampling] = (
            {"*": resampling} if isinstance(resampling, str) else {**resampling}
        )
        default = named.pop("*", "nearest")
        unknown = named.keys() - set(self.spatial_vars)
        if unknown:
            raise KeyError(f"Resampling for unknown bands: {sorted(map(str, unknown))}")

        methods: dict[Hashable, Resampling] = {}
        for name in self.spatial_vars:
            method = named.get(name, default)
            # Averaging IDs 4 and 6 would invent class 5. A mask keeps its labels' attrs.
            band = self._data[name]
            is_classes = band.cf.is_flag_variable and band.dtype != bool
            if is_classes and method not in ("nearest", "mode"):
                if name in named:
                    raise RasterValidationError(
                        "To preserve class IDs, resample with 'nearest' or 'mode'.",
                        variable=name,
                    )
                method = "nearest"
            methods[name] = method

        # ODC would take the fill code for saving as the code of the current pixels.
        source = self._data.drop_encoding()

        # ODC takes one method per call.
        parts = []
        for method in dict.fromkeys(methods.values()) or [default]:
            others = [name for name, used in methods.items() if used != method]
            part = source.drop_vars(others).odc.reproject(
                how,
                resampling=method,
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
            parts.append(part)

        # The parts share their grid and the variables without pixels.
        projected = cast(
            "Dataset",
            xr.merge(parts, compat="override", join="exact", combine_attrs="override"),
        )
        return projected[list(self._data.data_vars)]

    def crop(
        self, geometry: Geometry, *, apply_mask: bool = True, all_touched: bool = True
    ) -> Dataset:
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
            Dataset on the part of the grid the geometry covers. Variables
            without pixels are never masked.

        Examples:
            >>> field = scene.gs.mask_and_scale().gs.crop(region.extent)
        """
        window = self._data.odc.crop(geometry, apply_mask=False)
        if apply_mask:
            # ODC cannot mask a variable without both spatial dimensions.
            bands = window[list(self.spatial_vars)]
            window = window.assign(bands.odc.mask(geometry, all_touched=all_touched))
        return cast("Dataset", window)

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
    ) -> Dataset:
        """Reduce decoded observations into calendar intervals.

        Args:
            freq: Pandas interval, such as `"MS"` for monthly groups.
            method: Reduction for each group. First and last select a common
                observation across bands at each location.
            dim: Datetime dimension to group, in chronological order.
            interpolation: Optional interpolation for gaps between groups.
            min_count: Minimum valid observations required for a sum.
            closed: Interval edge to include.
            label: Interval edge to use as the date.
            origin: Anchor for fixed-length intervals.
            offset: Shift applied to the anchor.

        Returns:
            Dataset with interval labels and their start and end dates. Static
            variables stay unchanged. Values that describe one observation, such
            as `cloud_cover(time)`, are dropped with its date.

        Raises:
            RasterValidationError: A band is packed, or class IDs would be averaged.

        Examples:
            >>> monthly = scene.gs.mask_and_scale().gs.composite("MS", "median")
        """
        dated = self._data[
            [name for name in self.spatial_vars if dim in self._data[name].dims]
        ]

        # Take every band from the same date. Integers have no NaN, and masking
        # them would change their dtype.
        if method in ("first", "last") and any(
            band.dtype.kind == "f" for band in dated.data_vars.values()
        ):
            dated = dated.where(dated.notnull().to_dataarray().all("variable"))

        composites = {
            name: band.gs.composite(
                freq,
                method,
                dim=dim,
                interpolation=interpolation,
                min_count=min_count,
                closed=closed,
                label=label,
                origin=origin,
                offset=offset,
            )
            for name, band in dated.data_vars.items()
        }

        result = self._data.drop_dims(dim).assign(composites)
        order = [name for name in self._data.data_vars if name in result]
        return cast("Dataset", result[order])

    # Metadata properties read and change the xarray object's attrs directly.
    # Assigning None removes the attribute.

    @property
    def rgb(self) -> tuple[str, str, str] | None:
        """The variables drawn red, green and blue by default.

        Assign three names to choose them, or None to remove the choice. The
        assignment changes the Dataset's attrs in place. Reading returns None
        when a selection has dropped one of the variables.

        Raises:
            KeyError: An assigned name is not a variable.

        Examples:
            >>> scene.gs.rgb = ("B04", "B03", "B02")
            >>> scene.gs.rgb
            ('B04', 'B03', 'B02')
        """
        names = self._data.attrs.get("rgb")
        if names is None or not set(names) <= set(self._data.data_vars):
            return None
        # Files return the names as a list.
        return tuple(names)

    @rgb.setter
    def rgb(self, names: tuple[str, str, str] | None) -> None:
        for name in names or ():
            if name not in self._data.data_vars:
                raise KeyError(f"RGB channel {name!r} is not a variable")
        self._set_attr("rgb", names)

    @property
    def title(self) -> str | None:
        """Short human-readable name of the Dataset."""
        return self._data.attrs.get("title")

    @title.setter
    def title(self, value: str | None) -> None:
        self._set_attr("title", value)

    @property
    def summary(self) -> str | None:
        """Summary of the Dataset, which becomes a STAC Item's description."""
        return self._data.attrs.get("summary")

    @summary.setter
    def summary(self, value: str | None) -> None:
        self._set_attr("summary", value)

    @property
    def keywords(self) -> str | None:
        """Comma-separated keywords."""
        return self._data.attrs.get("keywords")

    @keywords.setter
    def keywords(self, value: str | None) -> None:
        self._set_attr("keywords", value)

    @property
    def license(self) -> str | None:
        """License of the data, such as an SPDX identifier."""
        return self._data.attrs.get("license")

    @license.setter
    def license(self, value: str | None) -> None:
        self._set_attr("license", value)

    def explore(
        self,
        band: str | None = None,
        *,
        rgb: tuple[str, str, str] | None = None,
        basemap: str | None = None,
        height: float = 1.0,
        cmap: str | None = None,
        alpha: float = 0.8,
    ) -> Explorer:
        """Open this raster on a web map with a sidebar to explore it.

        Choose a band or the declared RGB composite from Display in the sidebar. COGs use
        viewport windows and overviews. Computed arrays are indexed before
        execution, but an overview can still touch every source chunk.

        Args:
            band: Band to show first. None shows the composite `rgb` records,
                else the first band.
            rgb: Variables composed red, green and blue, offered and shown
                first.
            basemap: Basemap under the layers, as `viz.explore.page.map.BASEMAPS` names it.
                None uses the light basemap.
            height: Fraction of notebook output height (0 to 1, default 1) or pixels.
            cmap: Colormap of bands without classes.
            alpha: Opacity of this raster over the basemap.

        Returns:
            Explorer, shown by a notebook or served with `.servable()`.

        Raises:
            KeyError: A named variable is absent.
            ValueError: Both `band` and `rgb` are named.

        Examples:
            >>> ds.gs.explore()
            >>> ds.gs.explore("ndvi", basemap="Imagery") * fields
            >>> ds.gs.explore(rgb=("B08", "B04", "B03"))
        """
        from geosave.geodata.viz.explore.explorer import Explorer
        from geosave.geodata.viz.explore.layers.raster import RasterLayer

        layer = RasterLayer(self._data, band, rgb=rgb, cmap=cmap, alpha=alpha)
        return Explorer(layers=[layer], basemap=basemap, height=height)

    def plot(
        self,
        band: str | None = None,
        *,
        rgb: tuple[str, str, str] | None = None,
        cmap: str | Sequence[str] | None = None,
        clim: tuple[float, float] | None = None,
        nodata_color: str = "black",
        cols: int = 4,
        title: str | None = None,
        xlabel: str | None = None,
        show_location: bool = True,
    ) -> hv.Element | hv.Layout:
        """Draw one band of this raster, or a composite of three.

        A continuous band draws through `cmap`. A categorical band draws
        each class in its colour with a shared legend on the right.
        Repeated names and colours appear once. A composite draws its
        three variables red, green and blue. Naming neither draws the sole
        variable, else the composite `rgb` records.

        Args:
            band: Variable to draw.
            rgb: Variables drawn red, green and blue, such as a false-colour
                `("B08", "B04", "B03")`.
            cmap: Colormap of a band. Refused for classes and composites.
            clim: Colour limits of a band, or a composite's stretch onto
                `[0, 1]`. Refused for classes.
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
            Image or RGB element over this raster's grid, or a Layout of one
            panel per `time` value, `cols` wide.

        Raises:
            KeyError: A named variable is absent.
            ValueError: Both `band` and `rgb` are named, neither is while this
                raster carries several variables and records no composite, or
                the drawing refuses the raster.

        Examples:
            >>> hv.save(ds.gs.plot("ndvi"), "ndvi.png")
            >>> ds.gs.plot(rgb=("B08", "B04", "B03"), clim=(0.0, 0.3))
            >>> ds.gs.plot("ndvi", cmap="YlGn") + ds.gs.plot(rgb=("B04", "B03", "B02"))
        """
        from geosave.geodata.viz.plot.raster import draw_raster

        return draw_raster(
            self._data,
            band,
            rgb=rgb,
            cmap=cmap,
            clim=clim,
            nodata_color=nodata_color,
            cols=cols,
            title=title,
            xlabel=xlabel,
            show_location=show_location,
        )

    def mask_and_scale(self, *, dtype: DTypeLike | None = None) -> Dataset:
        """Decode the pixels of every variable with `xr.decode_cf`.

        Missing pixels become NaN, then the scale and offset apply. The packing
        moves from `attrs` to `encoding`, so unchanged values save as they were
        stored. Computing new values drops it.

        Args:
            dtype: Type of the decoded values, such as "float32" to halve the
                memory. None follows CF: the type of the scale and offset, which
                is float64 for Python numbers. Integers without a nodata code,
                scale or offset keep their type.

        Returns:
            Dataset of decoded values. Dask values stay lazy.

        Examples:
            >>> red = scene.gs.mask_and_scale().red
        """
        dataset = self._data.copy()

        # ODC names the fill code `nodata`; CF and xarray read `_FillValue`.
        for variable in dataset.data_vars.values():
            if "nodata" in variable.attrs:
                variable.attrs["_FillValue"] = variable.attrs.pop("nodata")

        # Dates, text and coordinates are decoded when a file is opened.
        decoded = xr.decode_cf(
            dataset, decode_times=False, decode_coords=False, concat_characters=False
        )

        if dtype is not None:
            for name, variable in decoded.data_vars.items():
                if variable.dtype.kind == "f":
                    # A copy keeps the encoding, so the values still save packed.
                    decoded[name] = variable.copy(data=variable.data.astype(dtype))

        return cast("Dataset", decoded)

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

        Only spatial variables are written. Their names become GDAL band
        descriptions. Before storing missing values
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

        return write_cog(
            self._data,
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

        Only spatial variables are written. Their names become GDAL band
        descriptions. Before storing missing values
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

        return write_geotiff(
            self._data,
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
        compute: Literal[False],
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        **write_options: Unpack[ZarrWriteOptions],
    ) -> Delayed: ...

    def to_zarr(
        self,
        path: URLPath,
        *,
        compute: bool = True,
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        **write_options: Unpack[ZarrWriteOptions],
    ) -> UPath | Delayed:
        """Write this raster as one Zarr store, every date and variable in it.

        Args:
            path: The store, ending in .zarr.
            compute: False returns one native `dask.Delayed`; computing it
                writes the store and returns its path.
            overwrite: Replace an existing store.
            storage_options: Filesystem options merged into the destination UPath.
            **write_options: Zarr storage options. Each entry in `encoding`
                replaces the settings of a named band or coordinate.

        Returns:
            Path of the store written, or one delayed result.

        Raises:
            ValueError: The destination does not end in .zarr.
            KeyError: An encoding key does not match a stored variable.
            FileExistsError: The store exists and overwrite is false.

        Examples:
            >>> ds.gs.to_zarr("scene.zarr")
        """
        from geosave.geodata.io.raster import zarr

        return zarr.write_zarr(
            self._data,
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
        compute: Literal[False],
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        **write_options: Unpack[NetCDFWriteOptions],
    ) -> Delayed: ...

    def to_netcdf(
        self,
        path: URLPath,
        *,
        compute: bool = True,
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        **write_options: Unpack[NetCDFWriteOptions],
    ) -> UPath | Delayed:
        """Write this raster as one netCDF file, every date and variable in it.

        Args:
            path: The file, ending in .nc, .nc4 or .cdf.
            compute: False returns one native `dask.Delayed`; computing it
                writes the file and returns its path.
            overwrite: Replace an existing file.
            storage_options: Filesystem options merged into the destination UPath.
            **write_options: NetCDF storage options. Each entry in `encoding`
                replaces the settings of a stored variable. Use `time_bnds`
                for the start and end of each observation period.

        Returns:
            Path of the file written, or one delayed result.

        Raises:
            ValueError: The destination does not end in a netCDF suffix.
            KeyError: An encoding key does not match a stored variable.
            FileExistsError: The file exists and overwrite is false.

        Examples:
            >>> ds.gs.to_netcdf("scene.nc")
        """
        from geosave.geodata.io.raster import netcdf

        return netcdf.write_netcdf(
            self._data,
            path,
            compute=compute,
            overwrite=overwrite,
            storage_options=storage_options,
            **write_options,
        )
