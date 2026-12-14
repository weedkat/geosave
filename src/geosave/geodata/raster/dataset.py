"""Read raster Datasets through the `gs` Dataset accessor.

Georeferencing is odc-geo's: the structure ODC produces is the structure
the accessor reads. CF axis attrs are written only into netCDF and Zarr files.

Examples:
    A raster without spatial coordinates has no grid, so `png.gs.geobox`
    returns None. With pixel coordinates it can have a grid even when its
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

from typing import TYPE_CHECKING, Any, Literal, Unpack, cast, overload

import cf_xarray  # noqa: F401  — registers the .cf accessor
import numpy as np
import odc.geo.xr  # noqa: F401  — registers the .odc accessor
import xarray as xr
from odc.geo.geobox import GeoBox

import geosave.geodata.raster.attrs as attrs
from geosave.geodata.conventions import (
    BAND_DIMENSION,
    DEFAULT_ITEM_ID_TEMPLATE,
)
from geosave.geodata.raster.utils.bands import assign_band_attrs
from geosave.geodata.raster.utils.tensor import (
    as_tensor,
    as_tensors,
    find_numpy_dtype,
    resolve_torch_dtype,
)

from .base import GeoRaster
from .datatree import check_node_name
from .rules import dataset as dataset_rules
from .transform.packing import shared_encoding
from .transform.temporal import Interpolation, Reducer

if TYPE_CHECKING:
    from collections.abc import Hashable, Mapping, Sequence
    from datetime import datetime, timedelta

    import holoviews as hv
    import pystac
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
    from geosave.typing import DataArray, Dataset, DataTree, StorageOptions, URLPath

    from .transform.extent import CropGeometry, Padding
    from .transform.warp import Resampling


class GeoDataset(GeoRaster["Dataset"]):
    """Read and transform one raster Dataset.

    Each member reads only what it needs, so a Dataset mid-computation still
    answers for its grid.

    Args:
        data: Dataset holding one raster.

    Examples:
        >>> ds = stac.load_dataset(items, geobox=grid)
        >>> ds.gs.geobox.shape
        (512, 512)
    """

    def to_tree(
        self,
        name: str = "ds",
        *,
        groups: Mapping[str, list[str]] | None = None,
    ) -> DataTree:
        """Place this Dataset in a named node, optionally partitioning its variables.

        Shared Dataset attrs stay on the named node. Group leaves keep all source
        coordinates, variable attrs and encoding, and share the source pixels.
        Time is not split and no STAC identity is inferred.

        Args:
            name: Name of the source node under an empty root.
            groups: Ordered child names mapped to variable-name lists. Every
                source variable must appear exactly once. None keeps the whole
                Dataset in the source node.

        Returns:
            New native DataTree with lazy, independently described raster leaves.

        Raises:
            ValueError: A name is invalid, a group is empty, or variables are
                missing, repeated or unknown.
            RasterValidationError: The Dataset has no raster variables or no grid.

        Examples:
            >>> tree = scene.gs.to_tree("s2", groups={"image": ["red", "nir"]})
            >>> tree["s2/image"].gs.to_dataset()
        """
        check_node_name(name)
        node = cast("DataTree", xr.DataTree(self._data))
        node.gs.validate()

        if groups is not None:
            node = node.gs.group(groups)

        return cast("DataTree", xr.DataTree(children={name: node}))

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
        """Reduce decoded observations into native calendar bins.

        For `"first"` and `"last"`, each pixel uses one date with all dated
        bands present. Other reducers operate independently on each band.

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

        from .transform.temporal import complete_observations

        complete = None
        dated = [band for band in self._data.data_vars.values() if dim in band.dims]
        # Decoded integer bands cannot contain NaN. Avoid promoting them
        # when every observation is already complete.
        if (
            method in ("first", "last")
            and len(dated) > 1
            and any(band.dtype.kind == "f" for band in dated)
        ):
            complete = complete_observations(self._data, dim=dim)

        bands = {}
        for name, band in self._data.data_vars.items():
            # A band without `dim`, such as a static elevation, passes through.
            if dim not in band.dims:
                bands[name] = band
                continue
            if complete is not None:
                band = band.where(complete)
            bands[name] = band.gs.composite(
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
        return cast("Dataset", xr.Dataset(bands, attrs=self._data.attrs))

    @property
    def variable_names(self) -> tuple[Hashable, ...]:
        """Return data variable names in Dataset order, excluding coordinates."""
        return tuple(self._data.data_vars)

    @property
    def rgb(self) -> tuple[str, str, str] | None:
        """Read the variables `Display.rgb` names for red, green and blue.

        STAC loading and GeoTIFF opening state it from band colours; `write_rgb`
        states it explicitly.

        Returns:
            The three variable names, or None where none are stated or a named
            variable is no longer a data variable.

        Raises:
            ValueError: The recorded composite is malformed.

        Examples:
            >>> ds.gs.write_rgb("B04", "B03", "B02").gs.rgb
            ('B04', 'B03', 'B02')
        """
        display = attrs.Display.from_attrs(self._data.attrs)
        if display is None or display.rgb is None:
            return None

        # Selecting variables keeps the Dataset attrs, so a stated name may be gone.
        if any(name not in self._data.data_vars for name in display.rgb):
            return None

        red, green, blue = display.rgb

        return red, green, blue

    @property
    def stac_collection(self) -> pystac.Collection | None:
        """Read the STAC Collection this raster was loaded from, None where it states none.

        Examples:
            >>> ds = stac.load_dataset(items, geobox=grid, stamps=[stac.stamps.stamp_collection])
            >>> ds.gs.stac_collection.id
            'sentinel-2-l2a'
        """
        import pystac

        stated = attrs.StacCollection.from_attrs(self._data.attrs)
        if stated is None or stated.collection is None:
            return None
        return pystac.Collection.from_dict(stated.collection)

    @property
    def stac_extensions(self) -> list[str]:
        """Read the STAC extension schema URIs this raster declares; empty where none.

        Examples:
            >>> ds = stac.load_dataset(items, geobox=grid, stamps=[stac.stamps.stamp_collection])
            >>> ds.gs.stac_extensions
            ['https://stac-extensions.github.io/eo/v1.1.0/schema.json']
        """
        stated = attrs.StacCollection.from_attrs(self._data.attrs)
        if stated is None or stated.extensions is None:
            return []
        return list(stated.extensions)

    @property
    def acdd(self) -> attrs.ACDD | None:
        """Read what the whole dataset is, None where its root states no ACDD key."""
        return attrs.ACDD.from_attrs(self._data.attrs)

    def write_acdd(self, acdd: attrs.ACDD | None) -> Dataset:
        """Write what the whole dataset is onto its root attrs.

        Every ACDD key is replaced first, so no stale one survives.

        Args:
            acdd: Description to state. None removes every ACDD key.

        Returns:
            Shallow copy of the Dataset; pixels are not copied.

        Examples:
            >>> ds.gs.write_acdd(attrs.ACDD(title="Forest")).gs.acdd.title
            'Forest'
        """
        if acdd is None:
            return attrs.clear_attrs(self._data, attrs.ACDD)
        return attrs.stamp_attrs(self._data, acdd)

    def reproject(
        self,
        how: GeoBox | SomeCRS,
        *,
        resampling: Resampling = "nearest",
        resolution: SomeResolution | None = None,
    ) -> Dataset:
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
            ValueError: The grid is missing, a variable does not span the grid,
                an integer band lacks a required nodata code, or `resampling`
                would blend class IDs.

        Examples:
            >>> ds.gs.reproject("EPSG:3857").gs.crs.epsg
            3857
            >>> srtm.gs.reproject(scene.gs.geobox, resampling="bilinear")
        """

        bands = {}
        for name, band in self._data.data_vars.items():
            bands[name] = band.gs.reproject(
                how, resampling=resampling, resolution=resolution
            )
        return cast("Dataset", xr.Dataset(bands, attrs=self._data.attrs))

    def mask(
        self, mask: xr.DataArray | np.ndarray, *, fill: float | int | None = None
    ) -> Dataset:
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

        bands = {}
        for name, band in self._data.data_vars.items():
            bands[name] = band.gs.mask(mask, fill=fill)
        return cast("Dataset", xr.Dataset(bands, attrs=self._data.attrs))

    def crop(self, region: CropGeometry, *, mask: bool = True) -> Dataset:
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
            >>> ds.gs.crop(region.extent)
        """
        from .transform.extent import crop

        return cast("Dataset", crop(self._data, region, mask=mask))

    def crop_to_grid(
        self,
        geobox: GeoBox,
        *,
        mode: Padding = "constant",
        constant_value: int | float = 0,
    ) -> Dataset:
        """Take the pixels of an aligned grid, padding where it leaves this raster.

        The crop preserves the pixel grid. Dask-backed pixels stay lazy, including
        padding. A file opened with `chunks=None` can read pixels during padding.

        Args:
            geobox: Grid sharing this raster's CRS and pixel size, offset by
                whole pixels, such as `ds.gs.geobox[:128, :128]`. It may extend past
                the raster edges.
            mode: How pixels outside the raster are filled, as in `numpy.pad`.
            constant_value: Fill for `"constant"`, keeping the dtype.

        Returns:
            Dataset on exactly `geobox`; time and other coordinates, nodata and other attrs are kept.

        Raises:
            ValueError: This raster has no regular grid, or `geobox` is not
                pixel-aligned with it or does not overlap it.

        Examples:
            >>> chip = ds.gs.crop_to_grid(ds.gs.geobox[0:224, 0:224])
            >>> chip.gs.region.extent.centroid
            <Geometry ...>
        """

        from .transform.extent import crop_to_grid

        return cast(
            "Dataset",
            crop_to_grid(self._data, geobox, mode=mode, constant_value=constant_value),
        )

    def _target_variables(self, target: list[str] | None) -> Sequence[Hashable]:
        """Select variables for metadata writes without treating a name as characters."""
        if isinstance(target, str):
            raise TypeError(
                "target must be a list of variable names, "
                f"for example target=[{target!r}]"
            )

        return self.variable_names if target is None else target

    def write_nodata(
        self,
        value: float | int | None,
        *,
        target: list[str] | None = None,
    ) -> Dataset:
        """Write the stored value standing for nodata pixels.

        On decoded bands this sets the storage code in encoding.
        Pixels stay unchanged. Use `mask(..., fill=...)` to replace old codes.

        Args:
            value: Stored value marking nodata. None clears it.
            target: List of variable names; None writes every data variable,
                and an empty list writes none.

        Returns:
            New Dataset whose named variables carry `value` as their fill.

        Raises:
            TypeError: `target` is a string instead of a list of names.
            KeyError: `target` names something that is not a data variable.
            ValueError: A named variable's dtype cannot hold `value`.

        Examples:
            >>> ds.gs.write_nodata(0).red.attrs["_FillValue"]
            0
            >>> ds.gs.write_nodata(-9999, target=["elevation"])
        """
        written = self._data.copy()
        for name in self._target_variables(target):
            written[name] = self._data[name].gs.write_nodata(value)
        return written

    def write_flags(
        self,
        class_map: Mapping[int, str] | None,
        color_map: ColorMap | None = None,
        *,
        target: list[str] | None = None,
    ) -> Dataset:
        """Write the class each stored value stands for, and its colour.

        Plots then name and colour the classes, and a GeoTIFF or Zarr written
        afterwards carries them.

        Args:
            class_map: Stored value mapped to class name. None removes the
                flags and colours.
            color_map: Stored value mapped to hex or RGB colour. None writes
                names only.
            target: List of variable names; None writes every data variable,
                and an empty list writes none.

        Returns:
            New Dataset whose named variables carry the flags.

        Raises:
            TypeError: `target` is a string instead of a list of names.
            KeyError: `target` names something that is not a data variable.
            ValueError: `color_map` contains a value absent from `class_map`.

        Examples:
            >>> labels.gs.write_flags({0: "water", 1: "trees"}, {0: "#419bdf", 1: "#397d49"})
        """
        written = self._data.copy()
        for name in self._target_variables(target):
            written[name] = self._data[name].gs.write_flags(class_map, color_map)
        return written

    def write_packing(
        self,
        packing: attrs.CFPacking | None,
        *,
        target: list[str] | None = None,
    ) -> Dataset:
        """Write how stored values decode to physical values; pixels are unchanged.

        Args:
            packing: Scale, offset, missing codes and valid limits in stored
                units. None clears those declarations. On decoded bands
                the declarations belong to encoding.
            target: List of variable names; None writes every data variable,
                and an empty list writes none.

        Returns:
            New Dataset whose named variables carry the packing.

        Raises:
            TypeError: `target` is a string instead of a list of names.
            KeyError: `target` names something that is not a data variable.

        Examples:
            >>> packing = attrs.CFPacking(scale_factor=1e-4, add_offset=-0.1)
            >>> ds.gs.write_packing(packing, target=["B04", "B08"])
        """
        written = self._data.copy()
        for name in self._target_variables(target):
            written[name] = self._data[name].gs.write_packing(packing)
        return written

    def write_spectral(
        self,
        common_name: str | None,
        *,
        center_wavelength: float | None = None,
        full_width_half_max: float | None = None,
        target: list[str] | None = None,
    ) -> Dataset:
        """Write where in the spectrum the named variables were measured.

        Args:
            common_name: Band name shared across sensors, e.g. `"red"`.
            center_wavelength: Centre of the band, in micrometres.
            full_width_half_max: Width at half peak response, in micrometres.
            target: List of variable names; None writes every data variable,
                and an empty list writes none.

        Returns:
            New Dataset whose named variables carry the description.

        Raises:
            TypeError: `target` is a string instead of a list of names.
            KeyError: `target` names something that is not a data variable.

        Examples:
            >>> ds.gs.write_spectral("red", center_wavelength=0.665, target=["B04"])
        """
        written = self._data.copy()
        for name in self._target_variables(target):
            written[name] = self._data[name].gs.write_spectral(
                common_name,
                center_wavelength=center_wavelength,
                full_width_half_max=full_width_half_max,
            )
        return written

    def write_rgb(self, red: str, green: str, blue: str) -> Dataset:
        """Name the three data variables to draw as an RGB composite.

        A false-colour composite can draw near-infrared as red without
        changing the band's spectral role. The GeoTIFF writer maps the
        choice to GDAL colour interpretations.

        Args:
            red: Variable drawn as the red channel.
            green: Variable drawn as the green channel.
            blue: Variable drawn as the blue channel.

        Returns:
            New Dataset whose attrs state the composite.

        Raises:
            KeyError: A name is not a data variable.
            ValueError: One variable is named for two channels.

        Examples:
            >>> ds.gs.write_rgb("B04", "B03", "B02").gs.plot()
        """
        channels = [red, green, blue]
        for name in channels:
            if name not in self._data.data_vars:
                raise KeyError(f"RGB channel {name!r} is not a data variable")

        return attrs.stamp_attrs(self._data, attrs.Display(rgb=channels))

    def to_array(self, dim: str = BAND_DIMENSION) -> DataArray:
        """Stack variables lazily along `band`, in their existing order.

        Native `Dataset.to_array` stacks, broadcasting dims and promoting
        dtypes as xarray does. Stacked pixels share one meaning, so every
        variable must state the same `CFPacking`, `CFFlags` and units, which
        the stack keeps in its attrs. The stack retains a shared storage
        encoding and descriptive Dataset attrs. Only the variables supply
        packing, flags and units. Each variable's other attrs become coords
        along `dim`, as stacked STAC bands carry `wavelength`, so
        `to_dataset` returns them to their variables.

        Args:
            dim: Name of the stacking dimension, as in native `to_array`.

        Returns:
            Array shaped `(*axes, dim, y, x)`. No packing is applied.

        Raises:
            ValueError: The raster already spans `dim`, or a band attribute
                would replace a coordinate.
            RasterValidationError: The Dataset has no grid, or two
                variables state different pixel meaning.

        Examples:
            >>> image = ds[["B04", "B08"]].gs.to_array().astype("float32")
            >>> image.dims
            ('time', 'band', 'y', 'x')
        """
        # Native to_array only warns, then builds an array with `dim` twice.
        if dim in self._data.dims:
            raise ValueError(
                f"this raster already spans {dim!r}, which stacking would name; "
                "pass another dim or rename it first"
            )

        self.validate(dataset_rules.same_pixel_meaning)

        spatial = cast("tuple[str, str]", self.spatial_dims)
        array = self._data.to_array(dim=dim).transpose(..., dim, *spatial)

        # Dataset attrs must never reactivate packing on decoded variables.
        meaning = {*attrs.CFPacking.KEYS, *attrs.CFFlags.KEYS, "units"}
        for key in meaning:
            array.attrs.pop(key, None)

        first = self._data[self.variable_names[0]]
        packing = first.gs.packing
        flags = first.gs.flags
        if packing is not None:
            array = attrs.stamp_attrs(array, packing)
        if flags is not None:
            array = attrs.stamp_attrs(array, flags)
        if "units" in first.attrs:
            array.attrs["units"] = first.attrs["units"]

        array.encoding = shared_encoding(self._data.data_vars.values()) or {}

        band_attrs = (band.attrs for band in self._data.data_vars.values())
        array = assign_band_attrs(array, band_attrs, dim=dim, shared=meaning)

        return cast("DataArray", array)

    def explore(
        self,
        band: str | None = None,
        *,
        rgb: tuple[str, str, str] | None = None,
        basemap: str | None = None,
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
        return Explorer(layers=[layer], basemap=basemap)

    def plot(
        self,
        band: str | None = None,
        *,
        rgb: tuple[str, str, str] | None = None,
        cmap: str | Sequence[str] | None = None,
        clim: tuple[float, float] | None = None,
        cols: int = 4,
        title: str | None = None,
        xlabel: str | None = None,
    ) -> hv.Element | hv.Layout:
        """Draw one band of this raster, or a composite of three.

        A band draws through `cmap`; one whose CF flags list classes draws
        each class in its colour, named in a shared legend to the figure's
        right. Repeated names and colours appear once. A composite draws its
        three variables red, green and blue. Naming neither draws the sole
        variable, else the composite `rgb` records.

        Args:
            band: Variable to draw.
            rgb: Variables drawn red, green and blue, such as a false-colour
                `("B08", "B04", "B03")`.
            cmap: Colormap of a band. Refused for classes and composites.
            clim: Colour limits of a band, or a composite's stretch onto
                `[0, 1]`. Refused for classes.
            cols: Columns a `time` axis lays panels into. Ignored otherwise.
            title: Panel title above the axes. None suppresses automatic
                titles.
            xlabel: Caption below the axes. None uses the raster's
                reverse-geocoded location; an empty string suppresses it.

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
            >>> ds.gs.plot("ndvi", cmap="YlGn") + ds.gs.write_rgb("B04", "B03", "B02").gs.plot()
        """
        from geosave.geodata.viz.plot.raster import draw_raster

        return draw_raster(
            self._data,
            band,
            rgb=rgb,
            cmap=cmap,
            clim=clim,
            cols=cols,
            title=title,
            xlabel=xlabel,
        )

    @overload
    def to_numpy(
        self, *, dtype: DTypeLike | None = None, context: None = None
    ) -> np.ndarray: ...

    @overload
    def to_numpy(
        self,
        *,
        dtype: DTypeLike | None = None,
        context: Mapping[str, ContextReader[xr.Dataset]],
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]: ...

    def to_numpy(
        self,
        *,
        dtype: DTypeLike | None = None,
        context: Mapping[str, ContextReader[xr.Dataset]] | None = None,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
        """Read the variables stacked, as a model reads one sample, and the requested context.

        Every axis besides the grid leads, then the variables, then the grid
        pair — torchgeo's `[T, C, H, W]`. No batch axis is added, so one raster
        is one sample. Order the variables with xarray before stacking them.
        Context is read before any pixel.

        Args:
            dtype: Cast applied to each variable before stacking. None keeps the
                source dtype, which every variable must then share.
            context: Model input names mapped to the readers of their arrays.
                A reader is a function of this Dataset, such as
                `CONTEXT_READERS[Centroid]`.
                None reads no context.

        Returns:
            Pixels shaped `(*axes, band, y, x)`; with `context`, the pixels and
            the context arrays keyed as `context`.

        Raises:
            RasterValidationError: The raster lacks a grid or fails the
                `stackable` check after the cast.
            ValueError: A reader refuses the raster.

        Examples:
            >>> ds[["B04", "B08"]].gs.to_numpy().shape
            (2, 2, 256, 256)
            >>> context_inputs = {"centroid": read_centroid}
            >>> pixels, context = ds.gs.to_numpy(context=context_inputs)
        """
        from geosave.geodata.raster.context.readers import read_context

        raster = self._data if dtype is None else self._data.astype(dtype)
        raster.gs.validate(dataset_rules.stackable)
        context_arrays = None if context is None else read_context(self._data, context)

        spatial = cast("tuple[str, str]", self.spatial_dims)
        array = raster.to_array(dim=BAND_DIMENSION)
        pixels = array.transpose(..., BAND_DIMENSION, *spatial).values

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
        context: Mapping[str, ContextReader[xr.Dataset]],
    ) -> tuple[torch.Tensor, ContextTensors]: ...

    def to_tensor(
        self,
        *,
        dtype: str | torch.dtype | None = None,
        context: Mapping[str, ContextReader[xr.Dataset]] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ContextTensors]:
        """Read the stacked variables and the requested context as `to_numpy` does, as tensors.

        Args:
            dtype: Torch dtype or its string name. None keeps the pixel dtype.
                A dtype NumPy cannot hold, such as bfloat16, reads as float32.
            context: Model input names mapped to readers, as for `to_numpy`.

        Returns:
            Pixel tensor shaped `(*axes, band, y, x)`; with `context`, the pixel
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

    def mask_and_scale(self) -> Dataset:
        """Decode the Dataset's CF values, coordinates and relationships lazily.

        Missing codes and values outside the stored limits become NaN
        before scaling. Consumed declarations move to encoding for the writer.
        """
        from .transform.packing import decode_pixels

        return cast("Dataset", decode_pixels(self._data, decode_coords=True))

    def normalize(self, mean: Mapping[str, float], std: Mapping[str, float]) -> Dataset:
        """Standardize each variable lazily as `(value - mean) / std`, with its own statistics.

        The values are no longer physical, so attrs describing them are dropped;
        variable names, coordinates and the grid stay.

        Args:
            mean: Each variable's mean, by variable name.
            std: Each variable's standard deviation, by variable name.

        Returns:
            Dataset of standardized variables.

        Raises:
            KeyError: A variable has no mean or no std.

        Examples:
            >>> ds.gs.normalize(mean={"B04": 0.11, "B08": 0.26}, std={"B04": 0.07, "B08": 0.10})
            <xarray.Dataset> ...
        """
        names = set(mean).intersection(std, self._data.data_vars)
        missing = set(self._data.data_vars) - names
        if missing:
            raise KeyError(f"no mean and std for {sorted(missing, key=str)}")

        normalized = self._data.copy()
        for name in names:
            normalized[name] = (self._data[name] - mean[name]) / std[name]

        return normalized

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
            **write_options: Supported xarray Zarr write options.

        Returns:
            Path of the store written, or one delayed result.

        Raises:
            ValueError: The destination does not end in .zarr.
            KeyError: An encoding name is no variable of the raster.
            FileExistsError: The store exists and overwrite is false.

        Examples:
            >>> ds.gs.to_zarr("scene.zarr")
        """
        from geosave.geodata.raster.io import zarr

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
            **write_options: Supported xarray netCDF write options.

        Returns:
            Path of the file written, or one delayed result.

        Raises:
            ValueError: The destination does not end in a netCDF suffix.
            KeyError: An encoding name is no variable of the raster.
            FileExistsError: The file exists and overwrite is false.

        Examples:
            >>> ds.gs.to_netcdf("scene.nc")
        """
        from geosave.geodata.raster.io import netcdf

        return netcdf.write_netcdf(
            self._data,
            path,
            compute=compute,
            overwrite=overwrite,
            storage_options=storage_options,
            **write_options,
        )

    def publish_items(
        self,
        root: URLPath,
        *,
        id_template: str = DEFAULT_ITEM_ID_TEMPLATE,
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        cog_options: COGWriteOptions | Mapping[str, Any] | None = None,
    ) -> list[StacItem]:
        """Publish one COG per variable and one STAC Item per observation.

        Each variable names an asset. A variable's `band` dimension stays
        inside its file. To group variables into one asset, stack them with
        `gs.to_array()` and publish the resulting array.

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
            ValueError: Dates are missing, IDs repeat or an asset cannot be written.
            FileExistsError: A COG exists and overwrite is false.

        Examples:
            >>> items = series.gs.publish_items("maps/assets")
            >>> catalog = gs.stac.create_catalog(items)
        """
        from geosave.geodata.stac.raster.publish import publish_datasets

        assets = {str(name): self._data[[name]] for name in self._data.data_vars}
        return publish_datasets(
            assets,
            root,
            id_template=id_template,
            overwrite=overwrite,
            storage_options=storage_options,
            cog_options=cog_options,
        )
