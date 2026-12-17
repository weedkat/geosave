"""Load pixels from STAC Items and apply explicit metadata stamps."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal, TypedDict, Unpack

import odc.stac
import pystac
import xarray as xr
from odc.geo import CRS, MaybeCRS, Resolution, SomeResolution
from odc.geo.geobox import GeoBox, GeoboxAnchor
from odc.loader.types import Band_DType, RasterSource, ReaderDriverSpec
from odc.stac import ConversionConfig
from odc.stac.model import ParsedItem

from geosave.geodata.products.stac.stamps import STAMPS, Stamp, stamp_nodata
from geosave.typing import Dataset, DataTree, typed


class StacLoadOptions(TypedDict, total=False):
    """Keyword arguments for `load_dataset` and `load_native`.

    Attributes:
        bands: Band names or aliases to read. Omit to read all bands.
        groupby: Combine Items by `"time"`, `"solar_day"`, property or callable.
            Use `"id"` for one time step per Item.
        resampling: Resampling method or mapping from band name to method.
        dtype: Output type by band, or one type for all bands and properties.
        nodata: Fill value for missing pixels.
        chunks: Dask chunk sizes. Use `{}` for lazy reads or `None` for eager reads.
        pool: Thread pool or worker count for eager reads.
        crs: Output CRS, such as `"EPSG:32633"`.
        resolution: Pixel size in output CRS units.
        anchor: Align the output grid by pixel edges or centers.
        geobox: Exact output grid, including bounds, resolution and CRS.
        bbox: Bounds in degrees as (west, south, east, north).
        lon: Longitude bounds in degrees, paired with `lat`.
        lat: Latitude bounds in degrees, paired with `lon`.
        x: Horizontal bounds in output CRS units, paired with `y`.
        y: Vertical bounds in output CRS units, paired with `x`.
        like: Raster whose grid to match.
        geopolygon: Geometry whose bounds limit the output.
        intersects: Alias for `geopolygon`.
        progress: Progress wrapper such as `tqdm` for eager reads.
        fail_on_error: Set to False to skip failed reads.
        stac_cfg: ODC asset metadata and band aliases by collection.
        with_properties: Item properties to load per time step. Use unique
            output names to avoid overwriting bands or coordinates.
        patch_url: Function that rewrites each asset URL before reading.
        preserve_original_order: Keep input order when merging overlapping Items.
        driver: Reader ODC uses to open assets.
        fuse_func: Import path of a pixel merge function or mapping by band.

    Examples:
        >>> options = gs.stac.StacLoadOptions(bands=["red", "nir"], chunks={})
        >>> scene = gs.stac.load_dataset(items, **options)
    """

    bands: str | Sequence[str] | None
    groupby: str | Callable[[pystac.Item, ParsedItem, int], Any] | None
    resampling: str | dict[str, str] | None
    dtype: Band_DType
    nodata: float | None
    chunks: dict[str, int | Literal["auto"]] | None
    pool: ThreadPoolExecutor | int | None
    crs: MaybeCRS
    resolution: SomeResolution | None
    anchor: GeoboxAnchor | None
    geobox: GeoBox | None
    bbox: tuple[float, float, float, float] | None
    lon: tuple[float, float] | None
    lat: tuple[float, float] | None
    x: tuple[float, float] | None
    y: tuple[float, float] | None
    like: Any
    geopolygon: Any
    intersects: Any
    progress: Any
    fail_on_error: bool
    stac_cfg: ConversionConfig | None
    with_properties: Sequence[str | Mapping[str, Any]] | None
    patch_url: Callable[[str], str] | None
    preserve_original_order: bool
    driver: ReaderDriverSpec | None
    fuse_func: str | Mapping[str, str | None] | None


def load_dataset(
    items: Iterable[pystac.Item],
    *,
    stamps: Sequence[Stamp | str] = (),
    **options: Unpack[StacLoadOptions],
) -> Dataset:
    """Load STAC Items into one Dataset on a shared grid.

    Args:
        items: STAC Items with consistent band names and positions per collection.
        stamps: Stamp names such as `"eo"` or callables, applied in order.
            By default only nodata is stamped.
        **options: `StacLoadOptions`. Choose bands with `bands`, match a raster
            with `like`, or pass `geobox` for an exact grid.

    Returns:
        Dataset with one variable per band and one time step per Item group.
        Pass `chunks={}` to defer pixel reads.

    Raises:
        KeyError: Unknown stamp name.
        ValueError: ODC cannot load the requested bands or grid.

    Examples:
        >>> scene = gs.stac.load_dataset(items, bands=["red", "nir"], chunks={})
        >>> labels = gs.stac.load_dataset(label_items, like=scene, chunks={})

        >>> scene = gs.stac.load_dataset(
        ...     items, with_properties=["eo:cloud_cover"], stamps=["properties"]
        ... )
        >>> scene.eo_cloud_cover.attrs["stac_property"]
        'eo:cloud_cover'
    """
    items = list(items)
    stamp_functions = []
    for stamp in stamps:
        if isinstance(stamp, str):
            stamp = STAMPS[stamp]
        stamp_functions.append(stamp)

    # ODC and the stamps need the same property requests.
    stac_cfg = options.get("stac_cfg")
    properties = options.pop("with_properties", None)
    if properties is not None:
        stac_cfg = {**(stac_cfg or {}), "with_properties": list(properties)}
        options["stac_cfg"] = stac_cfg

    dataset = odc.stac.load(items, **options)
    dataset = stamp_nodata(dataset, items, stac_cfg)

    for stamp in stamp_functions:
        dataset = stamp(dataset, items, stac_cfg)

    return typed(dataset)


def group_native_bands(
    item: pystac.Item,
    bands: str | Sequence[str] | None = None,
    *,
    stac_cfg: ConversionConfig | None = None,
) -> tuple[tuple[CRS, Resolution, list[str]], ...]:
    """Group raster bands by source CRS and resolution without reading pixels.

    Args:
        item: One Item representing the collection's band layout.
        bands: Raster band names or aliases. Omit to group all raster bands.
        stac_cfg: ODC asset metadata and aliases for this collection.

    Returns:
        One `(crs, resolution, band_names)` tuple per group, finest first.

    Examples:
        >>> groups = gs.stac.group_native_bands(items[0], bands=["B04", "B11"])
        >>> for crs, resolution, bands in groups:
        ...     print(resolution.x, bands)
        10.0 ['B04']
        20.0 ['B11']
    """
    parsed = odc.stac.parse_item(item, stac_cfg)
    bands_by_grid: dict[tuple[CRS, Resolution], list[str]] = defaultdict(list)
    for name, source in parsed.resolve_bands(bands).items():
        if not isinstance(source, RasterSource):
            continue

        grid = source.geobox
        if not isinstance(grid, GeoBox) or grid.crs is None:
            raise ValueError(
                f"Missing source grid for band {name!r} in Item {item.id!r}"
            )

        bands_by_grid[grid.crs, grid.resolution].append(name)

    groups = []
    for (crs, resolution), band_names in bands_by_grid.items():
        groups.append((crs, resolution, band_names))

    groups.sort(key=lambda group: min(abs(group[1].x), abs(group[1].y)))
    return tuple(groups)


def load_native(
    items: Iterable[pystac.Item],
    *,
    stamps: Sequence[Stamp | str] = (),
    **options: Unpack[StacLoadOptions],
) -> DataTree:
    """Mosaic a collection into one DataTree leaf per source CRS and resolution.

    Args:
        items: Observations with the same band layout as the first Item.
        stamps: Stamp names or functions applied to each leaf after nodata.
        **options: `StacLoadOptions`. Choose raster bands with `bands`, Item properties
            with `with_properties` and a crop region with `bbox` or `geopolygon`.

    Returns:
        DataTree with leaves `grid_0`, `grid_1`, etc., finest first.
        ODC can resample pixels when source grids have different origins.

    Examples:
        >>> tree = gs.stac.load_native(items, bands=["B04", "B11"], chunks={})
        >>> for leaf in tree.leaves:
        ...     print(leaf.gs.geobox.resolution.x, list(leaf.data_vars))
        10.0 ['B04']
        20.0 ['B11']
    """
    items = list(items)
    if not items:
        raise ValueError("At least one STAC Item is required")

    groups = group_native_bands(
        items[0], options.get("bands"), stac_cfg=options.get("stac_cfg")
    )

    leaves = {}
    for index, (crs, resolution, bands) in enumerate(groups):
        options.update(bands=bands, crs=crs, resolution=resolution)
        leaves[f"grid_{index}"] = load_dataset(items, stamps=stamps, **options)

    return typed(xr.DataTree.from_dict(leaves))
