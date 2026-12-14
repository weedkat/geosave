"""Assemble named raster bands into one model input."""

from typing import cast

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

from .base import Step


class Stack(Step):
    """Combine selected rasters into one labelled model DataArray.

    Input bands must be decoded, share dimensions, coordinates and grid, and
    have unique names. Dated sources must already share time labels. Mixed
    dtypes require an explicit dtype. Without a cast the output keeps only
    storage instructions shared by all channels.

    Args:
        inputs: Source keys in channel order. Omit any auxiliary rasters
            such as a cloud mask from this list.
        output: Required raster key and DataArray name. A new key keeps all
            inputs. Naming an input replaces only that entry in the result.
            An existing key outside `inputs` raises a ValueError.
        dtype: Optional output pixel dtype, e.g. "float32". Class IDs and
            bit masks must fit this dtype exactly.
    """

    def __init__(
        self, *, inputs: list[str], output: str, dtype: str | None = None
    ) -> None:
        if not inputs or len(inputs) != len(set(inputs)):
            raise ValueError("Stack requires one or more unique inputs")
        self.inputs = inputs
        self.output = output
        self.dtype = dtype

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
        grid = rasters[inputs[0]].gs.geobox
        timeline = time_coordinates(rasters[inputs[0]])
        for name in inputs:
            raster = rasters[name]
            if grid is None or raster.gs.geobox != grid:
                raise ValueError(
                    f"Stack needs the same grid for {name!r} and {inputs[0]!r}; use AlignGrid"
                )

            if (TIME_COORDINATE in raster.dims) != (
                TIME_COORDINATE in rasters[inputs[0]].dims
            ):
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
                if (
                    "band" in band.coords
                    and source_coord is not None
                    and not source_coord.ndim
                ):
                    channel_attrs["raster"] = source_coord.values.item()
                    band = band.drop_vars("raster")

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

        shared_keys = set.intersection(
            *(set(dataset.attrs) for dataset in attr_sources)
        )
        shared_keys.difference_update(CFPacking.KEYS, CFFlags.KEYS, {"units"})
        attrs = xr.merge(attr_sources, combine_attrs="drop_conflicts").attrs
        image.attrs = {key: value for key, value in attrs.items() if key in shared_keys}
        common_flags = bands[0].gs.flags
        if common_flags is not None and all(
            band.gs.flags == common_flags for band in bands
        ):
            image = stamp_attrs(image, common_flags)

        units = bands[0].attrs.get("units")
        if units is not None and all(
            band.attrs.get("units") == units for band in bands
        ):
            image.attrs["units"] = units

        shared_meaning = {*CFFlags.KEYS, "units"}.intersection(image.attrs)
        image = assign_band_attrs(image, band_attrs, shared=shared_meaning)

        return {**rasters, self.output: image}
