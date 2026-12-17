"""Grid, time, STAC metadata and TIFF export for DataArrays and Datasets."""

from __future__ import annotations

from collections.abc import Hashable
from typing import TYPE_CHECKING, Any, Literal, Unpack, cast, overload

import numpy as np
import pandas as pd
import xarray as xr

import geosave.geodata.raster.attrs as attrs
from geosave.geodata.conventions import (
    BAND_DIMENSION,
    END_DATETIME,
    START_DATETIME,
    TIME_COORDINATE,
)
from geosave.geodata.region.region import GeoRegion

from . import rules as raster_rules
from .rules import common as common_rules

if TYPE_CHECKING:
    from dask.delayed import Delayed
    from affine import Affine
    from odc.geo import CRS, BoundingBox, Resolution
    from odc.geo.geobox import GeoBox
    from pandas.core.resample import TimeGrouper
    from upath import UPath

    from geosave.geodata.raster.io.geotiff import COGWriteOptions, GTiffWriteOptions
    from geosave.geodata.utils.datetime import DateRange
    from geosave.typing import StorageOptions, URLPath


def _datetime_index(coord: xr.DataArray) -> pd.DatetimeIndex:
    """Read a scalar or vector of dates without interpreting numbers as epochs."""
    dates = pd.Index(np.atleast_1d(coord.to_numpy()))
    if not isinstance(dates, pd.DatetimeIndex):
        raise TypeError(
            f"the {coord.name!r} coordinate holds {coord.dtype}, not datetimes"
        )

    return dates


class GeoRaster[DataT: xr.Dataset | xr.DataArray]:
    """Read the grid, time and STAC properties of one DataArray or Dataset."""

    def __init__(self, data: DataT) -> None:
        """Bind the xarray object.

        Args:
            data: Band or raster Dataset to read through this accessor.
        """
        self._data = data

    def _tiff_dataset(self) -> xr.Dataset:
        """Represent one observation as a Dataset with one variable per TIFF band."""
        raster = self._data
        if isinstance(raster, xr.Dataset):
            return raster
        if BAND_DIMENSION in raster.dims:
            return raster.gs.to_dataset()
        return raster.to_dataset()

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

        Each Dataset variable or labelled band becomes one TIFF band.
        Give a single DataArray a name with `rename` before writing it.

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
        from .io.geotiff import write_cog

        return write_cog(
            self._tiff_dataset(),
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

        Each Dataset variable or labelled band becomes one TIFF band.
        Give a single DataArray a name with `rename` before writing it.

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
        from .io.geotiff import write_geotiff

        return write_geotiff(
            self._tiff_dataset(),
            path,
            compute=compute,
            overwrite=overwrite,
            storage_options=storage_options,
            tiff_tags=tiff_tags,
            **options,
        )

    @property
    def stac_coords(self) -> dict[str, Hashable]:
        """Map each STAC property key to its coordinate name.

        Raises:
            ValueError: Multiple coordinates declare the same STAC property.

        Examples:
            >>> ds.gs.stac_coords["eo:cloud_cover"]
            'cloud'
        """
        coord_names: dict[str, Hashable] = {}
        for coord_name, coord in self._data.coords.items():
            stac_property = attrs.StacProperty.from_attrs(coord.attrs)
            if stac_property is None:
                continue

            key = stac_property.name
            if key in coord_names:
                raise ValueError(
                    f"Coordinates {coord_names[key]!r} and {coord_name!r} "
                    f"both declare STAC property {key!r}"
                )

            coord_names[key] = coord_name

        return coord_names

    def read_stac_properties(self) -> dict[str, Any]:
        """Read one Item's STAC property values from scalar marked coordinates.

        Only the marked coordinates are loaded. Raster pixels stay lazy.

        Returns:
            Each STAC property name mapped to its scalar value, omitting
            missing values. Datetimes keep their native precision.

        Raises:
            ValueError: A property has multiple coordinates or still holds one
                value per Item. Select one Item first for per-Item properties.

        Examples:
            >>> scene.isel(time=0).gs.read_stac_properties()
            {'eo:cloud_cover': 12.5, 'platform': 'sentinel-2b'}
        """
        coord_names = self.stac_coords
        for coord_name in coord_names.values():
            if self._data.coords[coord_name].ndim:
                raise ValueError(
                    f"Property coordinate {coord_name!r} has a dimension. "
                    "Use isel to select one Item first."
                )

        values: dict[str, Any] = {}
        for property_name, coord_name in coord_names.items():
            value = self._data.coords[coord_name].to_numpy()[()]
            if pd.isna(value):
                continue

            # NumPy's item() turns a nanosecond datetime into an integer.
            if isinstance(value, np.generic) and not isinstance(value, np.datetime64):
                value = value.item()

            values[property_name] = value

        return values

    @property
    def time_coordinate(self) -> xr.DataArray | None:
        """Read the `time` coordinate, the name ODC and odc-stac give it."""
        return self._data.coords.get(TIME_COORDINATE)

    @property
    def times(self) -> pd.DatetimeIndex | None:
        """Read the labels of the `time` dimension.

        Returns:
            Labels in axis order, or None without a `time` dimension. A scalar
            `time` coordinate dates one observation; it is not a timeline.

        Raises:
            TypeError: The `time` dimension does not hold datetimes.

        Examples:
            >>> ds.gs.times.strftime("%Y%m%d").tolist()
            ['20250601', '20250611']
        """
        if TIME_COORDINATE not in self._data.dims:
            return None

        times = self._data.get_index(TIME_COORDINATE)
        if not isinstance(times, pd.DatetimeIndex):
            raise TypeError(f"the `time` dimension holds {times.dtype}, not datetimes")

        return times

    def write_time_bounds(
        self,
        freq: str,
        *,
        dim: str = TIME_COORDINATE,
        label: Literal["left", "right"] | None = None,
    ) -> DataT:
        """Write bounds for existing resample labels without reading pixels.

        Coordinates must already hold bin labels produced with this sampling
        configuration, rather than raw observation timestamps.

        Args:
            freq: Pandas offset alias the cells span, such as "MS".
            dim: Coordinate holding the labels.
            label: Bin label edge, following native resample defaults.

        Returns:
            New raster with `start_datetime` and `end_datetime` coordinates on
            the temporal coordinate's dimensions; scalar ones for a scalar label.

        Raises:
            KeyError: No time coordinate exists.
            TypeError: The labels are not datetimes.
            ValueError: A label is not on an edge of `freq`.

        Examples:
            >>> monthly.gs.write_time_bounds("MS").end_datetime.values[0]
            numpy.datetime64('2025-02-01T00:00:00.000000000')
        """
        from pandas.tseries.frequencies import to_offset

        labels = self._data.coords[dim]
        values = _datetime_index(labels)
        step = to_offset(freq)
        edge = label or cast("TimeGrouper", pd.Grouper(freq=step)).label

        # Fixed-length steps such as "10D" accept every instant as an edge.
        for value in values:
            if not step.is_on_offset(value):
                raise ValueError(f"time label {value} is not on a {freq} edge")

        if edge == "left":
            starts, ends = values, values + step
        else:
            starts, ends = values - step, values

        starts = starts.to_numpy().reshape(labels.shape)
        ends = ends.to_numpy().reshape(labels.shape)

        return self._data.assign_coords(
            {START_DATETIME: (labels.dims, starts), END_DATETIME: (labels.dims, ends)}
        )

    @property
    def timespan(self) -> DateRange | None:
        """Read the earliest start and latest end, using labels for instants.

        Returns:
            Python datetime endpoints, or None without dates or with an empty
            time axis. Reads only coordinates.

        Raises:
            TypeError: The selected labels or bounds are not datetimes.
            ValueError: An endpoint would lose precision in a Python datetime.

        Examples:
            >>> monthly.gs.write_time_bounds("MS").gs.timespan
            (datetime.datetime(2025, 1, 1, 0, 0), datetime.datetime(2025, 3, 1, 0, 0))
        """
        labels = self.time_coordinate
        if self._data.sizes.get(TIME_COORDINATE) == 0 or (
            labels is not None and labels.size == 0
        ):
            return None

        coords = self._data.coords
        if START_DATETIME in coords:
            starts = _datetime_index(coords[START_DATETIME])
            ends = _datetime_index(coords[END_DATETIME])
        elif labels is not None:
            starts = ends = _datetime_index(labels)
        else:
            return None

        first, last = starts.min(), ends.max()
        if not isinstance(first, pd.Timestamp) or not isinstance(last, pd.Timestamp):
            return None

        if first.nanosecond or last.nanosecond:
            raise ValueError(
                "The timespan exceeds Python datetime precision. "
                "Choose microsecond-aligned endpoints before creating a region."
            )

        return first.to_pydatetime(), last.to_pydatetime()

    @property
    def spatial_dims(self) -> tuple[str, str] | None:
        """Find spatial dimension names in vertical, horizontal order, as ODC does.

        Returns:
            ``("y", "x")``, ``("latitude", "longitude")`` or another pair ODC
            recognizes, or None when it finds none.

        Examples:
            >>> scene["red"].gs.spatial_dims
            ('y', 'x')
        """
        return self._data.odc.spatial_dims

    @property
    def ydim(self) -> str | None:
        """Name the vertical spatial dimension, as `.odc.ydim` does."""
        dims = self.spatial_dims
        return None if dims is None else dims[0]

    @property
    def xdim(self) -> str | None:
        """Name the horizontal spatial dimension, as `.odc.xdim` does."""
        dims = self.spatial_dims
        return None if dims is None else dims[1]

    @property
    def chunk_heights(self) -> tuple[int, ...] | None:
        """Return the Dask chunk heights down the grid, or None when pixels are not in Dask.

        Raises:
            ValueError: Variables are chunked differently, as
                `Dataset.chunksizes` raises.

        Examples:
            >>> scene.chunk(y=512).gs.chunk_heights
            (512, 512)
        """
        return self._data.chunksizes.get(self.ydim)

    @property
    def chunk_widths(self) -> tuple[int, ...] | None:
        """Return the Dask chunk widths across the grid, or None when pixels are not in Dask.

        Raises:
            ValueError: Variables are chunked differently, as
                `Dataset.chunksizes` raises.

        Examples:
            >>> scene.chunk(x=512).gs.chunk_widths
            (512, 512)
        """
        return self._data.chunksizes.get(self.xdim)

    def validate(self, *rules: raster_rules.Rule[DataT]) -> None:
        """Check the grid and its pixel centers, then each rule, without reading pixels.

        Args:
            *rules: Rules the operation needs beyond a grid, such as
                `georeferenced` for a place on Earth, `decoded` for a band or
                `same_pixel_meaning` for a Dataset.

        Raises:
            RasterValidationError: The grid or a rule is broken. The error
                names the variable or node and how to fix it.

        Examples:
            >>> scene.gs.validate()
            >>> scene.gs.validate(georeferenced)
            >>> band.gs.validate(decoded)
            >>> scene.gs.validate(same_pixel_meaning)
        """
        common_rules.gridded(self._data)

        for rule in rules:
            rule(self._data)

    @property
    def geobox(self) -> GeoBox | None:
        """Read the selected pixel grid, or None if ODC finds no grid.

        A grid may exist without a CRS.

        Raises:
            NotImplementedError: Pixels are placed by ground control points.
        """
        from odc.geo.gcp import GCPGeoBox

        odc = self._data.odc
        grid = odc.geobox
        if isinstance(grid, GCPGeoBox):
            raise NotImplementedError(
                "Rasters placed by ground control points are not supported yet. "
                "Reproject onto a GeoBox with raster.odc.reproject(...) first."
            )

        if grid is None or grid.axis_aligned or 1 not in grid.shape:
            return grid

        x, y = odc.x, odc.y
        if x is None or y is None or x.ndim != 1 or y.ndim != 1:
            return grid

        # A rotated grid's axes are pixel positions. A lone row or column
        # spans one source pixel. ODC's default fallback is in CRS units,
        # which would apply the file's pixel size twice.
        from affine import Affine
        from odc.geo import resxy_
        from odc.geo.geobox import GeoBox
        from odc.geo.math import affine_from_axis

        original = Affine.from_gdal(
            *map(float, odc.crs_coord.attrs["GeoTransform"].split())
        )
        selection = affine_from_axis(
            x.values, y.values, fallback_resolution=resxy_(1, 1)
        )

        return GeoBox(grid.shape, original * selection, grid.crs)

    def _georeferenced_geobox(self) -> GeoBox:
        """Require a grid with a CRS before locating pixels on Earth."""
        self.validate(common_rules.georeferenced)

        return cast("GeoBox", self.geobox)

    @property
    def crs(self) -> CRS | None:
        """Read the coordinate reference system, if this object carries one.

        Returns:
            CRS the grid mapping coordinate names, or None if this object
            carries no locatable grid or the grid itself carries no CRS.
        """
        geobox = self.geobox
        return None if geobox is None else geobox.crs

    @property
    def crs_name(self) -> str | None:
        """Name the coordinate reference system briefly, for a reader.

        A CRS read back off `spatial_ref` prints its whole WKT, and odc's own
        `crs_str` prints whatever the CRS was built from, so neither is short
        enough to name one in a message.

        Returns:
            Its EPSG code as `"EPSG:32633"`, the projection's own name where
            it carries no code, or None if this object carries no CRS.

        Examples:
            >>> scene.gs.crs_name
            'EPSG:32633'
        """
        crs = self.crs
        if crs is None:
            return None
        return f"EPSG:{crs.epsg}" if crs.epsg else crs.proj.name

    @property
    def bounds(self) -> BoundingBox | None:
        """Read the grid's extent in its own CRS, if this object carries one.

        Returns:
            Bounding box covering every pixel, or None if this object
            carries no locatable grid.
        """
        geobox = self.geobox
        return None if geobox is None else geobox.boundingbox

    @property
    def resolution(self) -> Resolution | None:
        """Read the pixel size in CRS units, if this object carries one.

        Returns:
            Signed resolution along x and y, or None if this object carries
            no locatable grid.
        """
        geobox = self.geobox
        return None if geobox is None else geobox.resolution

    @property
    def transform(self) -> Affine | None:
        """Read the selected grid's pixel-to-world affine transform."""
        geobox = self.geobox
        return None if geobox is None else geobox.transform

    @property
    def aspect(self) -> float | None:
        """Read the width-to-height ratio in pixels, as `.odc.aspect` does."""
        geobox = self.geobox
        return None if geobox is None else geobox.aspect

    def map_bounds(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Read two opposite corners in latitude and longitude, in ODC order.

        Returns:
            Two `(latitude, longitude)` pairs. The grid orientation determines
            which corner comes first.

        Raises:
            RasterValidationError: The raster has no grid or no CRS.

        Examples:
            >>> scene.gs.map_bounds()
            ((45.1, 13.0), (45.0, 13.1))
        """
        return self._georeferenced_geobox().map_bounds()

    @property
    def region(self) -> GeoRegion:
        """Read this raster's grid footprint with its timespan.

        Returns:
            Region covering the grid and the selected observations.

        Raises:
            RasterValidationError: The raster has no grid, or no CRS to place it.
            TypeError: The selected labels or bounds are not datetimes.
            ValueError: A time endpoint would lose precision.

        Examples:
            >>> ds["ndvi"].gs.region.format("{lat:.2f}N_{lon:.2f}E_{start:%Y%m%d}")
            '45.00N_13.00E_20250601'
        """
        geobox = self._georeferenced_geobox()

        return GeoRegion(geobox.extent, timespan=self.timespan)
