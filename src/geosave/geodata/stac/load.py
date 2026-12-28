"""Load STAC rasters on a common grid or their native grids."""

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal, TypedDict, Unpack

import geopandas as gpd
import odc.stac
import pystac
import xarray as xr
from odc.geo import CRS, MaybeCRS, Resolution, SomeResolution
from odc.geo.geobox import GeoBox, GeoboxAnchor
from odc.geo.geom import Geometry
from odc.loader.types import Band_DType, RasterSource, ReaderDriverSpec
from odc.stac import ConversionConfig
from odc.stac.model import ParsedItem
from shapely.geometry.base import BaseGeometry

from geosave.typing import Dataset, DataTree, Raster, typed

from .extensions import classification, eo, raster

type _GeoPolygon = (
    Geometry | BaseGeometry | gpd.GeoSeries | gpd.GeoDataFrame | dict[str, Any]
)


class StacLoadOptions(TypedDict, total=False):
    """Keyword arguments for `load_dataset` and `load_native`.

    Attributes:
        bands: Band names or aliases to read. Omit to read all bands.
        groupby: Let ODC group Items by `"time"`, `"solar_day"`, property or callable.
            Use `"id"` for one time step per Item.
        resampling: Resampling method or mapping from band name to method.
        dtype: Output type by band, or one type for all bands and properties.
        nodata: Fill value for missing pixels.
        use_overviews: Let the raster reader use overviews for downsampling.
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
        with_properties: Item properties to load as coordinates along time.
            ODC reads a bare name such as `"eo:cloud_cover"` as float32 into
            `eo_cloud_cover`. Request text or dates with a mapping, such as
            `{"key": "platform", "dtype": "str"}`.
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
    use_overviews: bool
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
    like: Raster | GeoBox | None
    geopolygon: _GeoPolygon | None
    intersects: _GeoPolygon | None
    progress: Callable[..., Iterable[Any]] | None
    fail_on_error: bool
    stac_cfg: ConversionConfig | None
    with_properties: Sequence[str | Mapping[str, Any]] | None
    patch_url: Callable[[str], str] | None
    preserve_original_order: bool
    driver: ReaderDriverSpec | None
    fuse_func: str | Mapping[str, str | None] | None


def load_dataset(
    items: Iterable[pystac.Item],
    **options: Unpack[StacLoadOptions],
) -> Dataset:
    """Load STAC Items into one Dataset on a shared grid.

    Args:
        items: STAC Items with consistent band names and positions per collection.
            Each raster band carries its effective nodata as a CF fill value.
        **options: `StacLoadOptions`. Choose bands with `bands`, match a raster
            with `like`, or pass `geobox` for an exact grid. Use `with_properties`
            for Item properties.

    Returns:
        Dataset with one variable per band and one time step per Item group.
        The first Item supplying a band describes its spectrum and classes.
        Explicit ODC attributes override the corresponding STAC fields.
        Items supplying the band must agree on the effective scale and offset.
        Requested properties are coordinates along time. Pass `chunks={}`
        for lazy reads and use `.gs.mask_and_scale()` to decode the values.

    Raises:
        ValueError: ODC cannot load the requested bands, properties or grid,
            or Items disagree on a variable's calibration.

    Examples:
        >>> scene = gs.stac.load_dataset(items, bands=["red", "nir"], chunks={})
        >>> labels = gs.stac.load_dataset(label_items, like=scene, chunks={})

        >>> scene = gs.stac.load_dataset(items, with_properties=["eo:cloud_cover"])
        >>> scene.eo_cloud_cover.values
        array([12.5,  8. ], dtype=float32)
    """
    items = list(items)
    items_by_collection: dict[str | None, list[pystac.Item]] = defaultdict(list)
    for item in items:
        items_by_collection[item.collection_id].append(item)

    ds = odc.stac.load(items, **options)
    # Item properties describe each observation, so band arithmetic must skip them.
    ds = ds.set_coords(
        [name for name, var in ds.data_vars.items() if var.dims == ("time",)]
    )

    cfg = options.get("stac_cfg")
    layouts = [
        (odc.stac.extract_collection_metadata(group[0], cfg), group)
        for group in items_by_collection.values()
    ]
    for name in ds.data_vars:
        band = ds[name]
        sources = _resolve_band_sources(str(name), layouts)
        if sources:
            explicit = dict(band.attrs)
            band.attrs = _band_attrs(band, sources)

            asset, index = sources[0]
            class_map, color_map = classification.read_classes(
                asset, raster.read_band(asset, index)
            )
            if class_map:
                band.gs.class_map = class_map
                band.gs.color_map = color_map or None
            band.attrs.update(explicit)

        # Move the code from ODC's `nodata` attribute to CF's `_FillValue`.
        band.gs.nodata = band.gs.nodata

    return typed(ds)


def group_native_bands(
    item: pystac.Item,
    bands: str | Sequence[str] | None = None,
    *,
    stac_cfg: ConversionConfig | None = None,
) -> tuple[tuple[CRS, Resolution, list[str]], ...]:
    """Group raster bands by source CRS and resolution without reading raster values.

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
    **options: Unpack[StacLoadOptions],
) -> DataTree:
    """Mosaic a collection into one DataTree leaf per source CRS and resolution.

    Args:
        items: Observations with the same band layout as the first Item.
        **options: `StacLoadOptions`. Choose raster bands with `bands`, request
            Item properties with `with_properties` and crop with `bbox` or
            `geopolygon`. Each group supplies its own CRS and resolution.

    Returns:
        DataTree with leaves `grid_0`, `grid_1`, etc., finest first.
        ODC can resample pixels when source grids have different origins.

    Examples:
        >>> tree = gs.stac.load_native(items, bands=["B04", "B11"], chunks={})
        >>> for leaf in tree.leaves:
        ...     ds = leaf.to_dataset()
        ...     print(ds.odc.geobox.resolution.x, list(ds.data_vars))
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
        leaves[f"grid_{index}"] = load_dataset(items, **options)

    return typed(xr.DataTree.from_dict(leaves))


def _resolve_band_sources(
    name: str,
    layouts: Sequence[tuple[odc.stac.RasterCollectionMetadata, Sequence[pystac.Item]]],
) -> list[tuple[pystac.Asset, int]]:
    """Resolve a loaded name to its assets and zero-based positions per collection."""
    sources = []
    for layout, items in layouts:
        band = layout.get(name)
        if not isinstance(band, odc.stac.RasterBandMetadata) or band.extra_dims:
            continue
        key, position = layout.band_key(name)
        for item in items:
            if key in item.assets:
                sources.append((item.assets[key], position - 1))
    return sources


def _band_attrs(
    band: xr.DataArray, sources: Sequence[tuple[pystac.Asset, int]]
) -> dict[str, Any]:
    """Translate STAC calibration and spectral metadata to xarray attributes."""
    declarations = [raster.read_band(asset, index) for asset, index in sources]
    scale, offset, unit = raster.read_calibration(
        str(band.name),
        declarations,
        scale_override=band.attrs.get("scale_factor"),
        offset_override=band.attrs.get("add_offset"),
    )
    attrs: dict[str, Any] = {}
    if scale != 1:
        attrs["scale_factor"] = scale
    if offset != 0:
        attrs["add_offset"] = offset
    if unit is not None:
        attrs["units"] = unit

    asset, index = sources[0]
    attrs.update(eo.read_band(asset, index))
    return attrs
