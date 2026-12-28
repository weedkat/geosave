"""The `stac` accessor of a GeoDataFrame holding STAC Items."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, cast

import geopandas as gpd
import pandas as pd

from .item import item_from_record, to_item_dict
from .rules import Rule
from .rules import catalog as catalog_rules
from .utils.arrow import to_arrow
from .utils.collections import FOOTER_KEY, merge_collections, read_collections

if TYPE_CHECKING:
    import pystac
    from typing_extensions import Unpack
    from upath import UPath

    from geosave.geodata.stac.load import StacLoadOptions
    from geosave.geodata.viz.explore.explorer import Explorer
    from geosave.typing import Dataset, GeoDataFrame, StorageOptions, URLPath

    from geosave.geodata.io.vector.geoparquet import StacGeoParquetWriteOptions


@pd.api.extensions.register_dataframe_accessor("stac")
class GeoCatalog:
    """Convert, load and write the STAC Items of a GeoDataFrame.

    The Item columns identify a catalog. Each operation adds its own
    requirements, such as absolute asset hrefs when converting to Items.
    Collection definitions travel in `attrs["stac-geoparquet"]`. The `gs`
    accessor places, dates, draws and explores the rows.

    Raises:
        AttributeError: `rows` is not a GeoDataFrame.

    Examples:
        >>> catalog = stac.create_catalog([published_item])
        >>> recent = catalog[catalog["datetime"] >= pd.Timestamp("2025-06-01", tz="UTC")]
        >>> scene = recent.stac.to_dataset(chunks={})
    """

    def __init__(self, rows: pd.DataFrame) -> None:
        """Bind the accessor to one GeoDataFrame.

        Raises:
            AttributeError: The input is not a GeoDataFrame.
        """
        # pandas registers `stac` on every DataFrame; only a GeoDataFrame holds Items.
        if not isinstance(rows, gpd.GeoDataFrame):
            raise AttributeError(
                f"stac reads a GeoDataFrame, got {type(rows).__name__}"
            )
        self._rows = rows

    def validate(self, *rules: Rule) -> None:
        """Check the Item columns, then each rule in order.

        Args:
            *rules: Rules the operation adds, such as `at_most_one_collection`.

        Raises:
            VectorValidationError: A rule is broken; the error names the rows.

        Examples:
            >>> from geosave.geodata.vector.rules.catalog import unique_ids_per_collection
            >>> catalog.stac.validate(unique_ids_per_collection)
        """
        self._rows.gs.validate(catalog_rules.required_item_columns, *rules)

    @property
    def collections(self) -> dict[str, pystac.Collection]:
        """Return the Collections the table's footer metadata holds, by id.

        Raises:
            VectorValidationError: The rows are not STAC Items.
        """
        self.validate()
        return read_collections(self._rows.attrs)

    def to_items(self) -> list[pystac.Item]:
        """Convert the rows to native pystac Items, ready for `stac.load_dataset`.

        The stac-geoparquet library decodes the rows, and each Item links to
        the Collection the table defines for it.

        Returns:
            One Item per row, in row order, with WGS84 geometry.

        Raises:
            VectorValidationError: The rows lack Item columns or absolute asset hrefs.

        Examples:
            >>> scene = stac.load_dataset(catalog.stac.to_items(), chunks={})
        """
        self.validate(catalog_rules.absolute_asset_hrefs)
        return items_from_table(self._rows)

    def to_dataset(self, **options: Unpack[StacLoadOptions]) -> Dataset:
        """Load Items onto one grid, allowing at most one named collection.

        A shortcut for `stac.load_dataset(rows.stac.to_items(), ...)`. Use
        `stac.load_native` to group the bands by CRS and resolution.

        Args:
            **options: `StacLoadOptions`, such as `geobox`, `like`, `chunks`
                and `with_properties`.

        Returns:
            Dataset with the rows' bands and any requested properties.

        Raises:
            VectorValidationError: The rows lack Item columns or absolute
                asset hrefs, or name several collections.

        Examples:
            >>> scene = catalog.stac.to_dataset(chunks={}, with_properties=["eo:cloud_cover"])
        """
        from geosave.geodata.stac.load import load_dataset

        self.validate(
            catalog_rules.at_most_one_collection, catalog_rules.absolute_asset_hrefs
        )
        return load_dataset(items_from_table(self._rows), **options)

    def explore(
        self,
        *,
        basemap: str | None = None,
        height: float = 1.0,
    ) -> Explorer:
        """Browse Item rasters in the map’s data panel.

        Check a row to open its raster on its finest grid. Click a cell to
        zoom to the Item. Use `.gs.explore()` to draw footprints or
        `.stac.to_dataset()` to choose bands and a grid before opening.

        Args:
            basemap: Basemap under the layers. None uses the light basemap.
            height: Fraction of notebook output height (0 to 1, default 1) or pixels.

        Returns:
            Explorer, shown by a notebook or started with `.serve()`.

        Raises:
            VectorValidationError: The rows are not STAC Items.

        Examples:
            >>> catalog.stac.explore(basemap="Imagery")
            >>> fields.gs.explore() * catalog.stac.explore()
        """
        from geosave.geodata.viz.explore.explorer import Explorer

        return Explorer(catalogs={"Items": self._rows}, basemap=basemap, height=height)

    def to_geoparquet(
        self,
        path: URLPath,
        *,
        collections: Iterable[pystac.Collection] | None = None,
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        **options: Unpack[StacGeoParquetWriteOptions],
    ) -> UPath:
        """Write the Items to one stac-geoparquet file.

        Collection definitions and absolute asset hrefs are preserved.

        Args:
            path: Output path or URL ending in `.parquet` or `.geoparquet`.
            collections: Additional Collection definitions. Definitions of
                the same ID must agree with the table's own.
            overwrite: Replace an existing file when true.
            storage_options: Filesystem options merged into the destination UPath.
            **options: Compression, GeoParquet schema version and Parquet options.

        Returns:
            UPath of the file, carrying its filesystem options.

        Raises:
            FileExistsError: The path exists and overwrite is false.
            VectorValidationError: The rows lack Item columns or absolute
                asset hrefs, repeat an ID within a Collection, or name an
                undefined Collection.
            ValueError: Options conflict with the STAC encoding.
            TypeError: An option is unsupported or repeated.

        Examples:
            >>> catalog.stac.to_geoparquet("data/catalog.parquet")
            PosixUPath('data/catalog.parquet')
        """
        from geosave.geodata.io.vector.geoparquet import write_stac_geoparquet

        return write_stac_geoparquet(
            self._rows,
            path,
            collections=collections,
            overwrite=overwrite,
            storage_options=storage_options,
            **options,
        )


def create_catalog(
    items: Iterable[pystac.Item],
    *,
    collections: Iterable[pystac.Collection] = (),
) -> GeoDataFrame:
    """Lay Items out as an item table, one row per Item, as stac-geoparquet does.

    The stac-geoparquet library builds the columns. Item tables otherwise
    come from `StacClient.search`, `create_catalog` over published Items and reading a
    stac-geoparquet file.

    Args:
        items: Native PySTAC Items. A relative
            asset href is made absolute against its Item's self href.
            Inputs are not changed.
        collections: Collections the table carries beside the ones the Items
            link to, as a stac-geoparquet file's footer metadata does.

    Returns:
        Item table in WGS84, in the order given. No Items give the empty
        table, with the Item columns, that a search matching nothing returns.

    Raises:
        ValueError: Two definitions of one Collection disagree, or an asset
            href is relative and its Item states no self href, or a property
            name collides with a catalog column.

    Examples:
        >>> create_catalog(items)["id"].tolist()
        ['20250601T103000', '20250602T103000']
    """
    import pystac
    from stac_geoparquet.arrow import parse_stac_items_to_arrow

    item_dicts = []
    # Many Items can link to the same object. Keep distinct definitions of
    # one ID for conflict checking, but serialize each object only once.
    linked_collections = dict.fromkeys(collections)
    for item in items:
        link = item.get_single_link(pystac.RelType.COLLECTION)
        if link is not None and isinstance(link.target, pystac.Collection):
            linked_collections[link.target] = None
        item_dicts.append(to_item_dict(item))

    if item_dicts:
        arrow_table = parse_stac_items_to_arrow(
            item_dicts, drop_invalid_properties=False
        ).read_all()
        # Arrow's own column types are kept, as `open_vector` keeps them. The
        # `bbox` covering goes, as geopandas drops it on read: geometry states it.
        catalog = gpd.GeoDataFrame.from_arrow(
            arrow_table, to_pandas_kwargs={"types_mapper": pd.ArrowDtype}
        )
        del catalog["bbox"]
    else:
        catalog = gpd.GeoDataFrame(
            columns=pd.Index([*catalog_rules.ITEM_COLUMNS, "geometry"]),
            geometry="geometry",
            crs="EPSG:4326",
        )

    catalog.attrs[FOOTER_KEY] = {
        "collections": merge_collections(collections=linked_collections)
    }
    return cast("GeoDataFrame", catalog)


def concat_catalogs(catalogs: Sequence[gpd.GeoDataFrame]) -> GeoDataFrame:
    """Concatenate item tables, keeping every Collection their footers define.

    Rows concatenate as native GeoPandas does, which refuses differing CRSs;
    pandas drops footers that differ, so the Collections are merged here.

    Args:
        catalogs: Item tables, as `create_catalog` or reading a file returns them.

    Returns:
        One table of every row, with a fresh index and every Collection.

    Raises:
        ValueError: No table is given, or two define one Collection differently.

    Examples:
        >>> concat_catalogs([optical_rows, radar_rows]).stac.collections.keys()
        dict_keys(['optical', 'radar'])
    """
    if not catalogs:
        raise ValueError("concat_catalogs needs at least one table")

    combined = cast("GeoDataFrame", pd.concat(catalogs, ignore_index=True))
    combined.attrs[FOOTER_KEY] = {"collections": merge_collections(catalogs)}
    return combined


def items_from_table(rows: gpd.GeoDataFrame) -> list[pystac.Item]:
    """Decode validated catalog rows in order using the table's CRS and footer."""
    from stac_geoparquet.arrow import stac_table_to_items

    if rows.empty:
        return []

    collections = read_collections(rows.attrs)
    records = stac_table_to_items(to_arrow(rows))
    return [item_from_record(record, collections) for record in records]
