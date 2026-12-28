"""Cloud, shadow and validity masks derived from Sentinel-2 bands."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, Any, cast

import dask.array as da
import numpy as np
import xarray as xr
from odc.geo.crs import CRS
from scipy.ndimage import gaussian_filter, uniform_filter

from geosave.errors import RasterValidationError
from geosave.geodata.conventions import PACKING_KEYS, TIME_COORDINATE
from geosave.typing import DataArray

if TYPE_CHECKING:
    from s2cloudless.cloud_detector import S2PixelCloudDetector

SCL_VALID_CLASSES = (
    2,  # dark area
    4,  # vegetation
    5,  # bare soil
    6,  # water
    7,  # unclassified
    11,  # snow/ice
)


def s2cloudless_mask(
    raster: xr.Dataset,
    *,
    b01: str,
    b02: str,
    b04: str,
    b05: str,
    b08: str,
    b8a: str,
    b09: str,
    b10: str,
    b11: str,
    b12: str,
    probability_threshold: float = 0.4,
) -> DataArray:
    """Flag cloud with s2cloudless, one chunk at a time.

    Needs Sentinel-2 L1C TOA reflectance in [0, 1]; prepare stored bands with
    `.gs.mask_and_scale()` first. Select bands by their variable names.

    Args:
        raster: Dataset decoded with `.gs.mask_and_scale()`.
        b01: Coastal aerosol variable name.
        b02: Blue variable name.
        b04: Red variable name.
        b05: Red-edge 1 variable name.
        b08: Near-infrared variable name.
        b8a: Narrow near-infrared variable name.
        b09: Water vapour variable name.
        b10: Cirrus variable name.
        b11: Shortwave-infrared 1 variable name.
        b12: Shortwave-infrared 2 variable name.
        probability_threshold: Cloud probability above which a pixel is flagged.

    Returns:
        Unnamed bool band, True where cloud, lazy when the inputs are.

    Raises:
        KeyError: A selected variable is absent.
        ValueError: An input is still packed or has integer values.
    """
    bands = tuple(
        raster[name] for name in (b01, b02, b04, b05, b08, b8a, b09, b10, b11, b12)
    )
    for band in bands:
        if any(band.attrs.get(key) is not None for key in PACKING_KEYS):
            raise RasterValidationError(
                "The values are packed. Decode them first with .gs.mask_and_scale().",
                variable=band.name,
            )
        if band.dtype.kind != "f":
            raise ValueError(
                f"s2cloudless needs floating-point L1C reflectance for {band.name!r}"
            )

    return _map_spatial_overlap(
        _s2cloudless_block,
        *bands,
        depth=3,
        dtype="bool",
        probability_threshold=probability_threshold,
    )


def cdi_cloud_mask(
    raster: xr.Dataset,
    *,
    b07: str,
    b08: str,
    b8a: str,
    cdi_threshold: float = -0.5,
    eps: float = 1e-6,
) -> DataArray:
    """Flag cloud with the Cloud Displacement Index.

    CDI = (V(B07/B8A) - V(B08/B8A)) / (V(B07/B8A) + V(B08/B8A)), where V is
    local variance. B08 is pre-smoothed to match B07/B8A's coarser native
    resolution. Missing observations are excluded from neighborhood estimates;
    an unavailable center pixel is not flagged as cloud.

    Args:
        raster: Dataset decoded with `.gs.mask_and_scale()`.
        b07: Band 7 variable name.
        b08: Band 8 variable name.
        b8a: Band 8A variable name.
        cdi_threshold: CDI below this is flagged as cloud.
        eps: Guards division by zero.

    Returns:
        Unnamed bool band, True where cloud, lazy when the inputs are.

    Raises:
        KeyError: A selected variable is absent.
    """
    return _map_spatial_overlap(
        _cdi_block,
        raster[b07],
        raster[b08],
        raster[b8a],
        depth=8,
        dtype="bool",
        cdi_threshold=cdi_threshold,
        eps=eps,
    )


def cirrus_cloud_mask(
    raster: xr.Dataset, *, b10: str, reflectance_threshold: float = 0.01
) -> DataArray:
    """Flag cirrus where Sentinel-2 Band 10 reflectance exceeds a threshold.

    Args:
        raster: Dataset decoded with `.gs.mask_and_scale()`.
        b10: Band 10 variable name.
        reflectance_threshold: Reflectance above which cirrus is flagged.

    Returns:
        Unnamed bool band, True where cirrus, lazy when the input is.

    Raises:
        KeyError: The selected variable is absent.
    """
    result = raster[b10].astype(np.float32) > reflectance_threshold
    return cast("DataArray", result.drop_attrs(deep=False).rename(None))


def scl_cloud_mask(
    raster: xr.Dataset,
    *,
    scl: str,
    cloud_classes: Sequence[int] = (3, 8, 9, 10),
) -> DataArray:
    """Flag clouds and cloud shadows in a Sentinel-2 L2A classification map.

    Args:
        raster: Dataset containing the scene classification layer.
        scl: Name of the classification variable.
        cloud_classes: SCL codes for shadows, medium and high probability
            clouds and thin cirrus by default.

    Returns:
        A lazy boolean band, True for the selected classes. Missing and
        saturated measurements have separate codes and remain unflagged.
    """
    result = raster[scl].isin(cloud_classes)
    return cast("DataArray", result.drop_attrs(deep=False).rename(None))


def scl_valid_mask(
    raster: xr.Dataset, *, scl: str, valid_classes: Sequence[int] = SCL_VALID_CLASSES
) -> DataArray:
    """Flag pixels valid under Sentinel-2 L2A's Scene Classification Layer.

    Sen2Cor's own per-pixel classification: 0=no data, 1=saturated, 2=dark,
    3=cloud shadow, 4=vegetation, 5=bare soil, 6=water, 7=unclassified,
    8/9=cloud med/high prob, 10=cirrus, 11=snow/ice.

    Args:
        raster: Dataset containing an SCL variable.
        scl: Scene Classification Layer variable name.
        valid_classes: SCL values retained as valid. The default includes dark
            areas and snow; pass a narrower set such as 4, 5, 6, and 7 when
            those should be excluded.

    Returns:
        Unnamed bool band, True where pixels are valid, lazy when the input is.

    Raises:
        KeyError: The selected variable is absent.
    """
    result = raster[scl].isin(valid_classes)
    return cast("DataArray", result.drop_attrs(deep=False).rename(None))


def shadow_mask(
    raster: xr.Dataset,
    *,
    cloud: str,
    sun_azimuth: str | float,
    shadow_distance_m: float = 500,
) -> DataArray:
    """Flag the ground cloud shadow is estimated to fall on.

    Shifts cloud pixels opposite the sun azimuth for up to
    `shadow_distance_m`, one pixel per step. Steps are counted along `x`, so
    pixels are taken as square.

    Args:
        raster: Dataset containing a boolean cloud mask on a metric grid.
        cloud: Cloud mask variable name.
        sun_azimuth: Coordinate or variable name holding degrees clockwise
            from north, scalar or along `time`, or a constant angle.
        shadow_distance_m: Furthest a shadow is projected, in metres.

    Returns:
        Unnamed bool band, True where shadow is estimated, on the mask's
        coordinates and lazy when it is.

    Raises:
        KeyError: A selected variable or coordinate is absent.
        ValueError: The mask is not boolean or sits on no metric grid, or the
            azimuth varies along anything but the mask's own dates.

    Examples:
        >>> shadow = shadow_mask(raster, cloud="cloud", sun_azimuth="sun_azimuth")
        >>> raster.assign(shadow=shadow).shadow.dtype
        dtype('bool')
    """
    mask = raster[cloud]
    if mask.dtype != bool:
        raise ValueError(f"cloud mask is {mask.dtype}, not boolean")
    geobox = mask.odc.geobox
    if cast("CRS", geobox.crs).units != ("metre", "metre"):
        raise ValueError(
            "cloud mask sits on no grid measured in metres, so a shadow distance "
            "in metres spans no known pixels; reproject it to a projected CRS first"
        )

    azimuth = (
        raster[sun_azimuth]
        if isinstance(sun_azimuth, str)
        else xr.DataArray(sun_azimuth)
    )
    if set(azimuth.dims) - {TIME_COORDINATE}:
        raise ValueError(
            f"sun azimuth varies along {list(azimuth.dims)}; expected a scalar "
            f"or along {TIME_COORDINATE!r}"
        )
    steps = round(shadow_distance_m / abs(geobox.resolution.x))
    if not azimuth.dims:
        return _project(mask, float(azimuth), steps)

    if TIME_COORDINATE not in mask.dims:
        raise ValueError("sun azimuth varies with time but the cloud mask does not")

    observation_count = mask.sizes[TIME_COORDINATE]
    shadow_masks = [
        _project(mask.isel(time=index), float(azimuth.isel(time=index)), steps)
        for index in range(observation_count)
    ]

    # Each date's slice carries scalar copies of the time-indexed coordinates.
    return xr.concat(
        shadow_masks,
        dim=mask.coords[TIME_COORDINATE],
        coords="minimal",
        compat="override",
    ).assign_coords(mask.coords)


@lru_cache(maxsize=4)
def _s2cloudless_detector(
    probability_threshold: float,
) -> S2PixelCloudDetector:
    """Load one detector per probability threshold and process."""
    from s2cloudless.cloud_detector import S2PixelCloudDetector

    return S2PixelCloudDetector(
        threshold=probability_threshold,
        all_bands=False,
    )


def _s2cloudless_block(
    *bands: np.ndarray,
    probability_threshold: float,
) -> np.ndarray:
    """Run s2cloudless over one block in the selected-band order."""
    stacked = np.stack(bands, axis=-1).astype(np.float32)
    batch = stacked[np.newaxis] if stacked.ndim == 3 else stacked
    masks = _s2cloudless_detector(probability_threshold).get_cloud_masks(batch)
    return masks[0] if stacked.ndim == 3 else masks


def _local_variance(
    values: np.ndarray,
    size: int | tuple[int, int, int] = 7,
) -> np.ndarray:
    """Compute finite-weighted local spatial variance."""
    valid = np.isfinite(values)
    observed = np.where(valid, values, 0)
    # SciPy accepts per-axis widths; its untyped default is inferred as int.
    weight = uniform_filter(valid.astype(np.float32), size=size)  # pyright: ignore[reportArgumentType]
    mean = np.divide(
        uniform_filter(observed, size=size),  # pyright: ignore[reportArgumentType]
        weight,
        out=np.full_like(values, np.nan),
        where=weight > 0,
    )
    mean_sq = np.divide(
        uniform_filter(observed**2, size=size),  # pyright: ignore[reportArgumentType]
        weight,
        out=np.full_like(values, np.nan),
        where=weight > 0,
    )
    return mean_sq - mean**2


def _cdi_block(
    b07: np.ndarray,
    b08: np.ndarray,
    b8a: np.ndarray,
    *,
    cdi_threshold: float,
    eps: float,
) -> np.ndarray:
    """Compute a CDI cloud mask over one block."""
    b07 = b07.astype(np.float32)
    b08 = b08.astype(np.float32)
    b8a = b8a.astype(np.float32)
    sigma = (0.0, 1.0, 1.0) if b08.ndim == 3 else 1.0
    window = (1, 7, 7) if b08.ndim == 3 else 7
    valid = np.isfinite(b07) & np.isfinite(b08) & np.isfinite(b8a)
    observed = np.isfinite(b08)
    weight = gaussian_filter(observed.astype(np.float32), sigma=sigma)
    b08 = np.divide(
        gaussian_filter(np.where(observed, b08, 0).astype(np.float32), sigma=sigma),
        weight,
        out=np.full_like(b08, np.nan),
        where=weight > 0,
    )
    b08 = np.where(observed, b08, np.nan)

    variance_b07 = _local_variance(b07 / (b8a + eps), size=window)
    variance_b08 = _local_variance(b08 / (b8a + eps), size=window)
    cdi = (variance_b07 - variance_b08) / (variance_b07 + variance_b08 + eps)
    return valid & (cdi < cdi_threshold)


def _project(cloud_mask: xr.DataArray, sun_azimuth_deg: float, steps: int) -> DataArray:
    """Project one observation eagerly or through its lazy spatial chunks."""
    return _map_spatial_overlap(
        _shadow_block,
        cloud_mask,
        depth=steps,
        dtype="bool",
        boundary=False,
        sun_azimuth_deg=sun_azimuth_deg,
        steps=steps,
    )


def _shadow_block(
    cloud_mask: np.ndarray, *, sun_azimuth_deg: float, steps: int
) -> np.ndarray:
    """Project one block's clouds along the shadow direction.

    Args:
        cloud_mask: Cloud block.
        sun_azimuth_deg: Sun azimuth in degrees, clockwise from north.
        steps: Pixels to project.

    Returns:
        Bool shadow block.
    """
    az_rad = np.radians(sun_azimuth_deg)
    col_step = -np.sin(az_rad)
    row_step = np.cos(az_rad)

    offsets = {(round(row_step * s), round(col_step * s)) for s in range(1, steps + 1)}
    offsets.discard((0, 0))

    shadow = np.zeros_like(cloud_mask, dtype=bool)
    for row_off, col_off in offsets:
        shifted = np.roll(cloud_mask, shift=(row_off, col_off), axis=(-2, -1))
        if row_off > 0:
            shifted[..., :row_off, :] = False
        elif row_off < 0:
            shifted[..., row_off:, :] = False
        if col_off > 0:
            shifted[..., :col_off] = False
        elif col_off < 0:
            shifted[..., col_off:] = False
        shadow |= shifted
    return shadow


def _map_spatial_overlap(
    func: Callable[..., np.ndarray],
    *fields: xr.DataArray,
    depth: int,
    dtype: str | np.dtype[Any],
    boundary: str | int | float | bool = "reflect",
    **func_kwargs: Any,
) -> DataArray:
    """Map a NumPy function over spatial arrays with chunk overlap.

    NumPy-backed fields run eagerly. Dask-backed fields use overlap on `y` and
    `x` and retain the first field's coordinates.

    Args:
        func: Function mapping equally shaped NumPy blocks to one output block.
        *fields: Bands selected from one Dataset, with the same dimensions.
            Dimension order follows the first field, which uses `y`, `x`,
            optionally preceded by `time`.
        depth: Halo width in pixels on each spatial side.
        dtype: Output dtype.
        boundary: Value or policy used to pad Dask chunk boundaries.
        **func_kwargs: Literal keyword arguments passed to `func`.

    Returns:
        DataArray on the first field's dimensions and coordinates.

    Raises:
        ValueError: Depth is negative, inputs use unsupported dimensions, or
            spatial chunks are smaller than `depth`.
    """
    if depth < 0:
        raise ValueError(f"Halo depth must not be negative, got {depth}")
    reference = fields[0]
    dims = tuple(str(dim) for dim in reference.dims)
    spatial = reference.odc.spatial_dims
    if spatial is None or dims not in (spatial, (TIME_COORDINATE, *spatial)):
        raise ValueError(
            f"Field has dimensions {dims}; expected spatial dimensions ODC "
            f"recognizes, optionally preceded by {TIME_COORDINATE!r}"
        )

    # A Dataset shares indexes but allows each variable its own dimension order.
    fields = tuple(field.transpose(*reference.dims) for field in fields)
    if not any(isinstance(field.data, da.Array) for field in fields):
        values: np.ndarray | da.Array = np.asarray(
            func(*(field.values for field in fields), **func_kwargs), dtype=dtype
        )
    else:

        def apply(*blocks: np.ndarray) -> np.ndarray:
            return np.asarray(func(*blocks, **func_kwargs), dtype=dtype)

        overlap = tuple(depth if dim in spatial else 0 for dim in dims)
        values = da.map_overlap(
            apply,
            *(da.asarray(field.data) for field in fields),
            depth=overlap,
            boundary=boundary,
            allow_rechunk=False,
            dtype=np.dtype(dtype),
            meta=np.array((), dtype=dtype),
        )

    # xarray names a DataArray after its dask array's key unless told otherwise.
    result = xr.DataArray(values, dims=reference.dims, coords=reference.coords)
    return cast("DataArray", result.rename(None))
