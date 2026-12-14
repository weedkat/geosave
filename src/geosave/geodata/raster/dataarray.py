"""The `gs` xarray DataArray accessor."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Unpack, cast, overload

import cf_xarray  # noqa: F401  — registers the .cf accessor
import numpy as np
import odc.geo.xr  # noqa: F401  — registers the .odc accessor
import rioxarray  # noqa: F401 registers .rio
import xarray as xr
from odc.geo.geobox import GeoBox

import geosave.geodata.raster.attrs as attrs
from geosave.geodata.conventions import BAND_DIMENSION, DEFAULT_ITEM_ID_TEMPLATE
from geosave.geodata.raster.utils.tensor import (
    as_tensor,
    as_tensors,
    find_numpy_dtype,
    resolve_torch_dtype,
)

from .base import GeoRaster
from .rules import dataarray as array_rules
from .transform.temporal import Interpolation, Reducer

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from datetime import datetime, timedelta

    import holoviews as hv
    import torch
    from dask.delayed import Delayed
    from numpy.typing import DTypeLike
    from odc.geo import SomeCRS, SomeResolution
    from upath import UPath

    from geosave.geodata.raster.context.typing import ContextReader, ContextTensors
    from geosave.geodata.raster.io.geotiff import COGWriteOptions
    from geosave.geodata.raster.io.netcdf import NetCDFWriteOptions
    from geosave.geodata.raster.io.zarr import ZarrWriteOptions
    from geosave.geodata.raster.utils.palette import ColorMap
    from geosave.geodata.stac.item import StacItem
    from geosave.geodata.utils.datetime import Freq
    from geosave.geodata.viz.explore.explorer import Explorer
    from geosave.typing import DataArray, Dataset, GeoDataFrame, StorageOptions, URLPath

    from .transform.extent import CropGeometry, Padding
    from .transform.vectorize import Connectivity
    from .transform.warp import Resampling


class GeoDataArray(GeoRaster["DataArray"]):
    """Read and transform one raster DataArray.

    An array holds a single band or a labelled stack. Pixel operations use
    the array's grid and CF metadata. Split a stack with `gs.to_dataset()`
    to recover each band's own attributes.

    Args:
        data: Raster band or stack, optionally spanning several dates.

    Examples:
        >>> ds["ndvi"].gs.plot(cmap="YlGn")
    """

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
        """Reduce decoded observations into native calendar bins.

        For `"first"` and `"last"`, all channels along `band` come from one
        date with no missing channels at that pixel.

        Args:
            freq: Pandas offset alias, such as "MS".
            method: Native reducer; class IDs permit only first or last.
            dim: Datetime dimension to resample, default "time".
            interpolation: Fill interior pixel gaps with linear or nearest
                interpolation after reduction. None keeps gaps. Lazy output is
                rechunked along dim. A per-scene STAC property no
                longer describes a bin and drops out; shared ones stay.
            min_count: For `"sum"`, require this many nonmissing observations
                per pixel before interpolation. None keeps native sum behavior.
            closed: Inclusive bin edge, following native resample defaults.
            label: Bin label edge, following native resample defaults.
            origin: Native resample origin.
            offset: Shift applied to the origin.

        Returns:
            Lazy composite whose `start_datetime`/`end_datetime` state each
            resample bin, with CF cell methods. Input cells are replaced. Empty
            bins keep their cell and, without interpolation, NaN pixels;
            all-missing sums default to zero unless `min_count` is set. Variance
            drops units for the caller to restate.

        Raises:
            ValueError: The selected datetime dimension is absent, active CF attrs require explicit
                `mask_and_scale()`, or class IDs would be reduced numerically.
        """
        from .transform.temporal import composite

        rules = [array_rules.decoded, array_rules.compatible_resampling(method)]
        if interpolation is not None:
            rules.append(array_rules.compatible_resampling(interpolation))

        self.validate(*rules)

        result = composite(
            self._data,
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
        return cast("DataArray", result)

    @property
    def nodata(self) -> float | int | None:
        """Read the active scalar nodata value, or None when none is declared."""
        packing = self.packing

        return packing.nodata if packing is not None else None

    @property
    def flags(self) -> attrs.CFFlags | None:
        """Read CF flags shared by the array or belonging to a selected channel."""
        flags = attrs.CFFlags.from_attrs(self._data.attrs)
        if flags is not None:
            return flags

        # Selecting a channel from a mixed stack leaves its legend on scalar coords.
        coords = self._data.coords
        if "flag_meanings" not in coords or coords["flag_meanings"].ndim:
            return None

        fields = {}
        for key in attrs.CFFlags.KEYS:
            if key in coords and not coords[key].ndim:
                value = coords[key].values[()]
                if value is not None:
                    fields[key] = value

        return attrs.CFFlags.from_attrs(fields)

    @property
    def color_map(self) -> dict[int, str] | None:
        """Map class IDs to their colours, or return None without classes.

        Examples:
            >>> ds["label"].gs.color_map
            {0: '#1F77B4', 1: '#0000FF'}
        """
        flags = self.flags
        if flags is None:
            return None

        return flags.color_map

    @property
    def is_categorical(self) -> bool:
        """Say whether values are class IDs that blending or ranking would destroy.

        Dtype does not say: Sentinel-2 reflectance and a land cover map are
        both integers. CF flags (`flag_values` or `flag_masks` with
        `flag_meanings`) mark the values as classes.

        Returns:
            True for a CF flag variable, otherwise False. Pixel values and
            dtype are not inspected.

        Examples:
            >>> scene.landcover.gs.is_categorical, scene.red.gs.is_categorical
            (True, False)
        """
        return self.flags is not None

    @property
    def description(self) -> attrs.CFDescription | None:
        """Read what this variable's values are (`long_name`, `standard_name`, `units`), or None."""
        return attrs.CFDescription.from_attrs(self._data.attrs)

    @property
    def packing(self) -> attrs.CFPacking | None:
        """Read this variable's active CF scale, offset and missing-value declarations."""
        from .transform.packing import active_packing

        return active_packing(self._data)

    @property
    def spectral(self) -> attrs.EOBand | None:
        """Read where in the spectrum this band was measured, or None."""
        return attrs.EOBand.from_attrs(self._data.attrs)

    def reproject(
        self,
        how: GeoBox | SomeCRS,
        *,
        resampling: Resampling = "nearest",
        resolution: SomeResolution | None = None,
    ) -> DataArray:
        """Warp pixels onto the grid a destination names.

        A destination grid is adopted whole — CRS, resolution, and extent — while a
        bare CRS only decides the projection, sizing the grid from this object.
        Output spatial axes are named by the destination grid, as ODC names
        them (``y/x`` projected, ``latitude/longitude`` geographic), and follow
        the other dimensions.
        Resampling excludes missing and out-of-range pixels. Where several
        missing codes or bounds have no single fill, call `mask_and_scale()`
        first. Decoded measurements use NaN on the destination grid.
        An integer band needs an unused nodata code when the destination
        extends beyond the source. Declare it with `gs.write_nodata()`.

        Args:
            how: Exact GeoBox or CRS to land on. Use reference.gs.geobox
                to match an existing raster.
            resampling: One ODC resampling method for the whole object.
            resolution: Output pixel size for a CRS destination, ignored for a
                GeoBox as in ODC. None keeps the ground sampling as closely as
                the new CRS allows. ODC sizes a CRS destination from the
                transformed footprint, so a new pixel size in the same CRS may
                gain a padded border; pass ``geobox.zoom_to(resolution=...)``
                for an exact one.

        Returns:
            New object on the destination grid, carrying its own `spatial_ref`.

        Raises:
            ValueError: The grid is missing, an integer band lacks a required
                nodata code, or `resampling` would blend class IDs.

        Examples:
            >>> ds.gs.reproject("EPSG:3857").gs.crs.epsg
            3857
            >>> srtm.gs.reproject(scene.gs.geobox, resampling="bilinear")
        """

        from .transform.warp import reproject

        self.validate(array_rules.compatible_resampling(resampling))

        return cast(
            "DataArray",
            reproject(self._data, how, resolution=resolution, resampling=resampling),
        )

    def mask(
        self, mask: xr.DataArray | np.ndarray, *, fill: float | int | None = None
    ) -> DataArray:
        """Make nodata every pixel `mask` does not keep.

        Args:
            mask: Boolean array, True where a pixel is kept. A DataArray
                names its own axes and may span fewer, broadcasting over the
                rest. A georeferenced mask must share the raster's grid.
                A NumPy array is read by position on the spatial axes.
            fill: Unused storage code for both existing and newly missing
                pixels. None keeps each band's declared code. Decoded
                measurements use NaN and retain the code in encoding.

        Returns:
            New object with unkept pixels marked missing.

        Raises:
            ValueError: `mask` is not boolean, has the wrong spatial shape, spans an
                axis this object does not, `fill` does not fit a dtype, or a
                stored integer band has no single fill and none is given.

        Examples:
            >>> clear = ds.gs.mask(ds.scl.isin([4, 5, 6, 7]))
        """

        from .transform.packing import mask_with_da, mask_with_np

        if isinstance(mask, np.ndarray):
            return cast("DataArray", mask_with_np(self._data, mask, fill=fill))

        extra_dims = set(mask.dims) - set(self._data.dims)
        if extra_dims:
            raise ValueError(f"mask spans axes the raster does not carry: {extra_dims}")

        return cast("DataArray", mask_with_da(self._data, mask, fill=fill))

    def crop(self, region: CropGeometry, *, mask: bool = True) -> DataArray:
        """Crop to a CRS-bearing region, optionally masking outside its geometry.

        Args:
            region: ODC geometry/bounds or GeoPandas geometries with a CRS.
            mask: Fill pixels outside the geometry with declared nodata.

        Returns:
            Lazy raster covering the region.

        Raises:
            TypeError: The crop input is unsupported or the ODC geometry lacks a CRS.
            ValueError: Region is empty, does not overlap, or masking lacks nodata.

        Examples:
            >>> band.gs.crop(region.extent)
        """
        from .transform.extent import crop

        return cast("DataArray", crop(self._data, region, mask=mask))

    def crop_to_grid(
        self,
        geobox: GeoBox,
        *,
        mode: Padding = "constant",
        constant_value: int | float = 0,
    ) -> DataArray:
        """Take the pixels of an aligned grid, padding where it leaves this raster.

        The crop preserves the pixel grid. Dask-backed pixels stay lazy, including
        padding. A file opened with `chunks=None` can read pixels during padding.

        Args:
            geobox: Grid sharing this raster's CRS and pixel size, offset by
                whole pixels, such as `da.gs.geobox[:128, :128]`. It may extend past
                the raster edges.
            mode: How pixels outside the raster are filled, as in `numpy.pad`.
            constant_value: Fill for `"constant"`, keeping the dtype.

        Returns:
            DataArray on exactly `geobox`; time and other coordinates, nodata and other attrs are kept.

        Raises:
            ValueError: This raster has no regular grid, or `geobox` is not
                pixel-aligned with it or does not overlap it.

        Examples:
            >>> chip = da.gs.crop_to_grid(da.gs.geobox[0:224, 0:224])
            >>> chip.gs.region.extent.centroid
            <Geometry ...>
        """

        from .transform.extent import crop_to_grid

        return cast(
            "DataArray",
            crop_to_grid(self._data, geobox, mode=mode, constant_value=constant_value),
        )

    def remap_flags(
        self, mapping: Mapping[int, int], *, nodata: int | None = None
    ) -> DataArray:
        """Replace each flag value of this categorical band by its mapped value.

        Several values may map to one, merging their classes. Dask-backed
        bands stay lazy; a value the mapping does not list raises when its
        block is read. The new codes replace the old legend and packing.
        Use `write_flags` to describe the new classes.

        Args:
            mapping: Every stored value mapped to its new value, of this
                band's dtype.
            nodata: New nodata value. Pixels at this band's nodata take it,
                whatever the mapping says. None requires the mapping to list
                the nodata value and leaves the result without nodata.

        Returns:
            New DataArray holding the mapped values, with `nodata` as its fill.

        Raises:
            ValueError: A pixel holds a value `mapping` does not list.
            OverflowError: A mapped value lies outside this band's dtype.

        Examples:
            >>> label.gs.remap_flags({1: 0, 2: 1, 3: 1, 10: 255}, nodata=255)
            <xarray.DataArray 'band_1' (y: 510, x: 510)> ...
        """
        from .transform.flags import remap_flags

        return cast("DataArray", remap_flags(self._data, mapping, nodata=nodata))

    def write_nodata(self, value: float | int | None) -> DataArray:
        """Write the stored value standing for this band's nodata pixels.

        A shorthand for the fill of `write_packing`, keeping scale and offset.
        On a decoded band, this sets the storage code in encoding.
        Pixels stay unchanged. Use `mask(..., fill=...)` to replace old codes.

        Args:
            value: Stored value marking nodata, of this band's own type. None
                clears it.

        Returns:
            New DataArray carrying `value` as its fill.

        Raises:
            ValueError: This band's dtype cannot represent `value`, such as NaN
                on integers.
            OverflowError: `value` lies outside this band's dtype.

        Examples:
            >>> ds["red"].gs.write_nodata(0).attrs["_FillValue"]
            0
        """
        from .transform.packing import storage_packing

        packing = storage_packing(self._data) or attrs.CFPacking()
        updated = packing.model_copy(
            update={"fill_value": value, "missing_value": None}
        )

        return self.write_packing(updated)

    def write_flags(
        self,
        class_map: Mapping[int, str] | None,
        color_map: ColorMap | None = None,
    ) -> DataArray:
        """Write the class each of this band's stored values stands for.

        Store names as CF flags and colours as `color_hints`. A partial
        colour map uses the default category palette for missing entries.

        Args:
            class_map: Stored value mapped to class name. None removes the
                flags and colours.
            color_map: Stored value mapped to hex or RGB colour. None writes
                names only.

        Returns:
            New DataArray carrying the flags.

        Raises:
            ValueError: `color_map` contains a value absent from `class_map`, or a
                value does not fit the active or stored pixel dtype.

        Examples:
            >>> ds["label"].gs.write_flags({0: "water", 1: "trees"})
        """
        from .transform.packing import storage_dtype

        band = self._data
        if "flag_meanings" in band.coords:
            band = band.drop_vars(
                [key for key in attrs.CFFlags.KEYS if key in band.coords]
            )

        if class_map is None:
            return attrs.clear_attrs(band, attrs.CFFlags)

        flags = attrs.CFFlags.model_validate(
            {"class_map": class_map, "color_map": color_map}
        )
        dtype = storage_dtype(band)
        if dtype != band.dtype:
            flags.check_dtype(band.dtype)

        return attrs.stamp_attrs(band, flags.for_dtype(dtype))

    def write_packing(self, packing: attrs.CFPacking | None) -> DataArray:
        """Write how this band's stored values decode to physical values.

        Sentinel-2 L2A is the usual case: ESA stores reflectance as
        `DN * 1e-4 + offset`, with offset 0 for processing baseline below 04.00
        and -0.1 (`BOA_ADD_OFFSET` -1000) from 04.00, January 2022; see
        https://sentinel.esa.int/web/sentinel/technical-guides/sentinel-2-msi/level-2a/product-formatting.

        Args:
            packing: Scale, offset, missing codes and valid limits in stored
                units. None clears those declarations. On decoded bands
                the declarations belong to encoding.

        Returns:
            New DataArray carrying the packing; its pixels are unchanged.

        Examples:
            >>> packing = attrs.CFPacking(scale_factor=1e-4, add_offset=-0.1, fill_value=0)
            >>> ds["B04"].gs.write_packing(packing).gs.packing.scale_factor
            0.0001
        """
        from .transform.packing import declare_packing

        return cast("DataArray", declare_packing(self._data, packing))

    def write_spectral(
        self,
        common_name: str | None,
        *,
        center_wavelength: float | None = None,
        full_width_half_max: float | None = None,
    ) -> DataArray:
        """Write where in the spectrum this band was measured.

        Args:
            common_name: Band name shared across sensors, e.g. `"red"`. None
                with no wavelength removes the spectral description.
            center_wavelength: Centre of the band, in micrometres.
            full_width_half_max: Width at half peak response, in micrometres.

        Returns:
            New DataArray carrying the description.

        Examples:
            >>> ds["B04"].gs.write_spectral("red", center_wavelength=0.665)
        """
        fields = {
            "common_name": common_name,
            "center_wavelength": center_wavelength,
            "full_width_half_max": full_width_half_max,
        }
        if all(value is None for value in fields.values()):
            return attrs.clear_attrs(self._data, attrs.EOBand)
        return attrs.stamp_attrs(self._data, attrs.EOBand(**fields))

    @overload
    def to_numpy(
        self, *, dtype: DTypeLike | None = None, context: None = None
    ) -> np.ndarray: ...

    @overload
    def to_numpy(
        self,
        *,
        dtype: DTypeLike | None = None,
        context: Mapping[str, ContextReader[xr.DataArray]],
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]: ...

    def to_numpy(
        self,
        *,
        dtype: DTypeLike | None = None,
        context: Mapping[str, ContextReader[xr.DataArray]] | None = None,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
        """Read the pixels with the grid pair last, and the requested context.

        Context is read before any pixel.

        Args:
            dtype: Cast applied to the pixels. None keeps their own dtype.
            context: Model input names mapped to the readers of their arrays.
                A reader is a function of this DataArray, such as
                `CONTEXT_READERS[Centroid]`.
                None reads no context.

        Returns:
            Pixels shaped `(*axes, y, x)`, other axes in this array's order;
            with `context`, the pixels and the context arrays keyed as `context`.

        Raises:
            RasterValidationError: The raster has no grid.
            ValueError: A reader refuses the raster.

        Examples:
            >>> ds["ndvi"].gs.to_numpy().shape
            (2, 256, 256)
            >>> context_inputs = {"epsg_code": read_epsg_code}
            >>> pixels, context = ds["ndvi"].gs.to_numpy(context=context_inputs)
        """
        from geosave.geodata.raster.context.readers import read_context

        self.validate()
        context_arrays = None if context is None else read_context(self._data, context)

        # Models read the grid pair last, as torch's [..., H, W].
        spatial = cast("tuple[str, str]", self.spatial_dims)
        raster = self._data if dtype is None else self._data.astype(dtype)
        pixels = raster.transpose(..., *spatial).values

        if context_arrays is None:
            return pixels

        return pixels, context_arrays

    @overload
    def to_tensor(
        self, *, dtype: str | torch.dtype | None = None, context: None = None
    ) -> torch.Tensor: ...

    @overload
    def to_tensor(
        self,
        *,
        dtype: str | torch.dtype | None = None,
        context: Mapping[str, ContextReader[xr.DataArray]],
    ) -> tuple[torch.Tensor, ContextTensors]: ...

    def to_tensor(
        self,
        *,
        dtype: str | torch.dtype | None = None,
        context: Mapping[str, ContextReader[xr.DataArray]] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ContextTensors]:
        """Read the pixels and the requested context as `to_numpy` does, as tensors.

        Args:
            dtype: Torch dtype or its string name. None keeps the pixel dtype.
                A dtype NumPy cannot hold, such as bfloat16, reads as float32.
            context: Model input names mapped to readers, as for `to_numpy`.

        Returns:
            Pixel tensor shaped `(*axes, y, x)`; with `context`, the pixel
            tensor and the context tensors keyed as `context`.

        Raises:
            RasterValidationError: As for `to_numpy`.
            KeyError: As for `to_numpy`.
            ValueError: A dtype name is unknown, or as for `to_numpy`.
            TypeError: The dtype is invalid or an array has no tensor equivalent.

        Examples:
            >>> pixels = raster.gs.to_tensor(dtype="float32")
            >>> context_inputs = {"centroid": read_centroid}
            >>> pixels, context = raster.gs.to_tensor(context=context_inputs)
        """
        target = resolve_torch_dtype(dtype)
        numpy_dtype = find_numpy_dtype(target)
        if context is None:
            return as_tensor(self.to_numpy(dtype=numpy_dtype), target)

        pixels, context_arrays = self.to_numpy(dtype=numpy_dtype, context=context)

        return as_tensor(pixels, target), as_tensors(context_arrays)

    def mask_and_scale(self) -> DataArray:
        """Decode CF packing with xarray, keeping coordinates and lazy pixels.

        Missing codes and values outside the stored limits become NaN
        before scaling. Consumed attrs move to encoding for the writer.
        Coordinates stay unchanged.
        """
        from .transform.packing import decode_band

        return cast("DataArray", decode_band(self._data))

    def publish_items(
        self,
        root: URLPath,
        *,
        id_template: str = DEFAULT_ITEM_ID_TEMPLATE,
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        cog_options: COGWriteOptions | Mapping[str, Any] | None = None,
    ) -> list[StacItem]:
        """Publish one COG per observation, keeping `band` labels in file order.

        The array name supplies the asset key. An unnamed array uses `"data"`.
        Use `rename` to choose another key.

        Args:
            root: Destination directory or URL prefix.
            id_template: `GeoRegion.format` template for unique Item IDs.
            overwrite: Replace existing COGs at the same paths.
            storage_options: Filesystem options for the destination.
            cog_options: `gs.io.COGWriteOptions` or a mapping of creation options.

        Returns:
            Items in time axis order, or a list of one Item for a scalar
            date or observation period.

        Raises:
            ValueError: Dates are missing, IDs repeat or the bands cannot share a COG.
            FileExistsError: A COG exists and overwrite is false.

        Examples:
            >>> items = image.rename("reflectance").gs.publish_items("assets")
        """
        from geosave.geodata.stac.raster.publish import publish_items

        key = str(self._data.name) if self._data.name is not None else "data"
        return publish_items(
            {key: self._data},
            root,
            id_template=id_template,
            overwrite=overwrite,
            storage_options=storage_options,
            cog_options=cog_options,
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
        """Write this band as one Zarr store, every date in it.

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
            KeyError: An encoding name is no variable of the band.
            FileExistsError: The store exists and overwrite is false.

        Examples:
            >>> ds["red"].gs.to_zarr("red.zarr")
        """
        from geosave.geodata.raster.io import zarr

        dataset = self._data.to_dataset() if dim is None else self.to_dataset(dim)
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
        """Write this band as one netCDF file, every date in it.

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
            KeyError: An encoding name is no variable of the band.
            FileExistsError: The file exists and overwrite is false.

        Examples:
            >>> ds["red"].gs.to_netcdf("red.nc")
        """
        from geosave.geodata.raster.io import netcdf

        dataset = self._data.to_dataset() if dim is None else self.to_dataset(dim)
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
        mask: xr.DataArray | np.ndarray | None = None,
        connectivity: Connectivity = 4,
    ) -> GeoDataFrame:
        """Polygonize contiguous values of this flag plane.

        This reads the flag values to build geometry. Missing codes and
        values outside the stored limits are excluded without scaling IDs.

        Args:
            value_name: Property column receiving each region's value.
            mask: Optional exact-grid mask selecting additional valid pixels.
                A DataArray names its axes. A NumPy array follows the grid order.
            connectivity: Four- or eight-neighbour region connectivity.

        Returns:
            One row per contiguous region, in this array's CRS. When CF
            flags name the class IDs, `class_name` gives each region's label.
            A scalar `time` coordinate becomes the `datetime` column.

        Raises:
            ValueError: The array, mask, name, connectivity or dtype is
                unsuitable for polygonization.

        Examples:
            >>> prediction.gs.vectorize(value_name="class")["class"].tolist()
            [1, 2]
        """

        from .transform.vectorize import vectorize

        return vectorize(
            self._data, value_name=value_name, mask=mask, connectivity=connectivity
        )

    def to_dataset(self, dim: str = BAND_DIMENSION) -> Dataset:
        """Split labelled raster bands into variables, as native `to_dataset(dim)`.

        As natively, the array's attrs become the Dataset attrs, except its
        packing, flags and units, which move to each band so its pixels keep
        their meaning. Each band keeps the storage dtype and packing.
        Coordinates along `dim` are read to recover the attributes that
        `Dataset.gs.to_array` stacked. Pixels stay lazy.

        Args:
            dim: Dimension whose unique labels name the output variables.
                Use native `array.to_dataset(name=...)` to wrap an array
                without splitting.

        Returns:
            Lazy Dataset, one variable per label of `dim`.

        Raises:
            ValueError: Two labels would name the same output variable.

        Examples:
            >>> bands = image.gs.to_dataset()
        """
        from .transform.packing import storage_encoding

        # Native splitting uses positional labels when a file was opened without indexes.
        image = self._data
        if dim in image.coords and dim not in image.xindexes:
            image = image.set_xindex(dim)

        if not image.get_index(dim).is_unique:
            raise ValueError(f"splitting {dim!r} requires unique variable names")

        packing = self.packing
        flags = self.flags
        units = image.attrs.get("units")
        recipe = storage_encoding(image)

        band_attrs = {
            name: coord.values
            for name, coord in image.coords.items()
            if coord.dims == (dim,) and name != dim
        }

        dataset = image.drop_vars(band_attrs).to_dataset(dim=dim)
        dataset = attrs.clear_attrs(dataset, attrs.CFPacking)
        dataset = attrs.clear_attrs(dataset, attrs.CFFlags)
        dataset.attrs.pop("units", None)

        for index, name in enumerate(dataset.data_vars):
            band = dataset[name]
            if packing is not None:
                band = attrs.stamp_attrs(band, packing)
            if flags is not None:
                band = attrs.stamp_attrs(band, flags)
            if units is not None:
                band.attrs["units"] = units

            for key, values in band_attrs.items():
                value = values[index]
                # Restore text as a Python string while retaining numeric precision.
                if isinstance(value, np.str_):
                    value = value.item()
                if value is not None:
                    band.attrs[key] = value

            band.encoding = dict(recipe)
            dataset[name] = band

        return cast("Dataset", dataset)

    def colorize(self, dim: str = BAND_DIMENSION) -> DataArray:
        """Bake the class colours this band carries into display channels.

        Reads `CFFlags`, colouring each pixel by the class its class ID names. The
        result holds colour rather than class IDs, so it draws without a legend;
        prefer `plot` where a named colorbar is wanted.

        Args:
            dim: Name of the colour channel dimension the result spans.

        Returns:
            Georeferenced array shaped `(*axes, dim, y, x)` valued in
            `[0, 1]`, whose `dim` coordinate is `("red", "green", "blue")`.
            A pixel no class names is absent on every channel.

        Raises:
            ValueError: The band lists no classes, or names a class carrying
                no colour.

        Examples:
            >>> ds["landcover"].gs.colorize().sizes["band"]
            3
        """

        from geosave.geodata.raster.utils.palette import parse_color

        self.validate()
        spatial = cast("tuple[str, str]", self.spatial_dims)
        color_map = self.color_map
        if color_map is None:
            raise ValueError(
                "the variable lists no classes, so its values name none to colour; "
                "write its flags with gs.write_flags, or compose channels with "
                "GeoDataset.to_array"
            )
        class_values = np.array(sorted(color_map))
        # One row per class, its red, green and blue in [0, 1].
        palette = np.array(
            [parse_color(color_map[value]) for value in class_values], dtype="float32"
        )
        palette /= 255.0

        def look_up(pixels: np.ndarray) -> np.ndarray:
            named = np.isin(pixels, class_values)
            rows = np.where(named, np.searchsorted(class_values, pixels), 0)
            return np.where(named[..., None], palette[rows], np.float32(np.nan))

        channels = xr.apply_ufunc(
            look_up,
            self.write_flags(None),
            output_core_dims=[[dim]],
            dask="parallelized",
            output_dtypes=[np.float32],
            dask_gufunc_kwargs={"output_sizes": {dim: 3}},
            keep_attrs=True,
        )

        # Keep coordinate attrs such as the CRS, while retiring the class band's attrs.
        return (
            channels.drop_attrs(deep=False)
            .assign_coords({dim: ["red", "green", "blue"]})
            .transpose(..., dim, *spatial)
            .rename(None)
        )

    def explore(
        self,
        *,
        basemap: str | None = None,
        cmap: str | None = None,
        alpha: float = 0.8,
    ) -> Explorer:
        """Open this band on a web map with a sidebar to explore it.

        A band with several dates shows one at a time, chosen in the sidebar.

        Args:
            basemap: Basemap under the layers, as `viz.explore.page.map.BASEMAPS` names it.
                None uses the light basemap.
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
        return Explorer(layers=[layer], basemap=basemap)

    def plot(
        self,
        *,
        cmap: str | Sequence[str] | None = None,
        clim: tuple[float, float] | None = None,
        cols: int = 4,
        title: str | None = None,
        xlabel: str | None = None,
    ) -> hv.Element | hv.Layout:
        """Draw this band through a colormap, or its classes in their colours.

        Draws the values as they stand, so decode a packed band first. A band
        listing classes in `CFFlags` draws each class in its colour, named in
        a shared legend to the figure's right. Repeated names and colours
        appear once.

        Args:
            cmap: Colormap. Refused for a band listing classes, whose palette
                is `CFFlags.color_hints`.
            clim: Colour limits. Refused for a band listing classes.
            cols: Columns a `time` axis lays panels into. Ignored otherwise.
            title: Panel title above the axes. None suppresses automatic
                titles.
            xlabel: Caption below the axes. None uses the band's
                reverse-geocoded location; an empty string suppresses it.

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
            cols=cols,
            title=title,
            xlabel=xlabel,
        )
