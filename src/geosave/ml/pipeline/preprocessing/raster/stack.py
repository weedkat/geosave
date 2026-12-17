"""Assemble named raster bands into one model input."""

from collections.abc import Iterator
from typing import Any, cast

import numpy as np
import pandas as pd
import xarray as xr

from geosave.geodata.conventions import TIME_COORDINATE
from geosave.geodata.raster.attrs import CFFlags, CFPacking, stamp_attrs
from geosave.geodata.raster.rules.dataarray import decoded
from geosave.geodata.raster.transform.packing import shared_encoding
from geosave.geodata.raster.utils.bands import assign_band_attrs
from geosave.geodata.raster.utils.rasters import time_coordinates
from geosave.typing import NamedRasters

from .base import RasterStep


class Stack(RasterStep):
    """Combine selected rasters into one labelled model DataArray.

    Input bands must be decoded, share dimensions, coordinates and grid, and
    have unique names. Dated sources must already share time labels. Mixed
    dtypes require an explicit dtype. Without a cast the output keeps only
    storage instructions shared by all channels.

    Args:
        inputs: Source keys in channel order. Defaults to `["image"]`. Omit
            auxiliary rasters such as a cloud mask.
        output: Raster key and DataArray name, defaulting to `image`. A new key keeps all
            inputs. Naming an input replaces only that entry in the result.
            An existing key outside `inputs` raises a ValueError.
        dtype: Optional output pixel dtype, e.g. "float32". Class IDs and
            bit masks must fit this dtype exactly.
    """

    def __init__(
        self,
        *,
        inputs: list[str] | None = None,
        output: str = "image",
        dtype: str | None = None,
    ) -> None:
        if inputs is None:
            inputs = ["image"]
        if not inputs or len(inputs) != len(set(inputs)):
            raise ValueError("Stack requires one or more unique inputs")
        self.inputs = inputs
        self.output = output
        self.dtype = dtype
        self.in_keys = inputs
        self.out_keys = [output]

    def __call__(self, rasters: NamedRasters) -> NamedRasters:
        """Return the full mapping with one (*axes, band, y, x) model input."""
        inputs = self.inputs
        if self.output in rasters and self.output not in inputs:
            raise ValueError(f"Stack output {self.output!r} already exists")

        attr_sources = []
        bands = []
        band_names = []
        band_attrs = []
        dtype = None if self.dtype is None else np.dtype(self.dtype)
        for name, raster in self._datasets(rasters):
            attr_sources.append(xr.Dataset(attrs=raster.attrs))
            for band_name, band in raster.data_vars.items():
                if band_name in band_names:
                    raise ValueError(f"Stack received duplicate band {band_name!r}")
                band.gs.validate(decoded)
                if bands and band.dims != bands[0].dims:
                    raise ValueError(
                        f"Stack needs matching dimensions for band {band_name!r}"
                    )
                if bands and dtype is None and band.dtype != bands[0].dtype:
                    raise ValueError(
                        "Stack needs an explicit dtype for mixed channel dtypes"
                    )

                band, channel_attrs = _prepare_band(band, name, dtype)
                bands.append(band)
                band_names.append(band_name)
                band_attrs.append(channel_attrs)

        if not bands:
            raise ValueError("Stack needs at least one band")

        image = xr.concat(
            bands,
            dim=pd.Index(band_names, name="band"),
            join="exact",
            coords="different",
            compat="equals",
            combine_attrs="drop",
        )
        spatial = cast("tuple[str, str]", bands[0].gs.spatial_dims)
        image = image.transpose(..., "band", *spatial).rename(self.output)
        if dtype is None:
            image.encoding = shared_encoding(bands) or {}

        image = _assign_shared_attrs(image, bands, attr_sources)
        shared_meaning = {*CFFlags.KEYS, "units"}.intersection(image.attrs)
        image = assign_band_attrs(image, band_attrs, shared=shared_meaning)

        return {**rasters, self.output: image}

    def _datasets(self, rasters: NamedRasters) -> Iterator[tuple[str, xr.Dataset]]:
        """Check each input against the first grid and expose its bands in order."""
        inputs = self.inputs
        reference = rasters[inputs[0]]
        grid = reference.gs.geobox
        timeline = time_coordinates(reference)
        for name in inputs:
            raster = rasters[name]
            if grid is None or raster.gs.geobox != grid:
                raise ValueError(
                    f"Stack needs the same grid for {name!r} and {inputs[0]!r}; use AlignGrid"
                )

            if (TIME_COORDINATE in raster.dims) != (TIME_COORDINATE in reference.dims):
                raise ValueError(f"Stack needs matching dimensions for raster {name!r}")
            if not time_coordinates(raster).equals(timeline):
                raise ValueError(
                    f"Stack needs matching time labels and bounds for {name!r}; use Composite for dated series"
                )

            if isinstance(raster, xr.DataArray):
                if "band" in raster.dims:
                    raster = raster.gs.to_dataset()
                else:
                    raster = raster.to_dataset(name=raster.name or name)

            yield name, raster


def _prepare_band(
    band: xr.DataArray, name: str, dtype: np.dtype | None
) -> tuple[xr.DataArray, dict[str, Any]]:
    """Preserve the band legend and source when casting or restacking a channel."""
    # Concatenating mixed integers can promote them to lossy float64.
    if dtype is not None:
        flags = band.gs.flags
        # A scalar selection still carries its old legend as coordinates.
        if "flag_meanings" in band.coords and not band.flag_meanings.ndim:
            band = band.gs.write_flags(None)

        if flags is not None:
            band = stamp_attrs(band, flags.for_dtype(dtype))

        band = band.astype(dtype)

    channel_attrs = {"raster": name, **band.attrs}
    # Selecting one channel leaves its source on a scalar coordinate.
    source_coord = band.coords.get("raster")
    if "band" in band.coords and source_coord is not None and not source_coord.ndim:
        channel_attrs["raster"] = source_coord.values.item()
        band = band.drop_vars("raster")

    return band, channel_attrs


def _assign_shared_attrs(
    image: xr.DataArray, bands: list[xr.DataArray], attr_sources: list[xr.Dataset]
) -> xr.DataArray:
    """Keep only common raster attributes, class flags and units on the stack."""
    shared_keys = set.intersection(*(set(dataset.attrs) for dataset in attr_sources))
    shared_keys.difference_update(CFPacking.KEYS, CFFlags.KEYS, {"units"})
    attrs = xr.merge(attr_sources, combine_attrs="drop_conflicts").attrs
    image.attrs = {key: value for key, value in attrs.items() if key in shared_keys}
    common_flags = bands[0].gs.flags
    if common_flags is not None and all(
        band.gs.flags == common_flags for band in bands
    ):
        image = stamp_attrs(image, common_flags)

    units = bands[0].attrs.get("units")
    if units is not None and all(band.attrs.get("units") == units for band in bands):
        image.attrs["units"] = units

    return image
