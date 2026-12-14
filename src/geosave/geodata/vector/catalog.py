"""The `stac` accessor of a GeoDataFrame holding STAC Items."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, cast

import geopandas as gpd
import pandas as pd

from geosave.geodata.stac.catalog.collections import read_collections

from .rules import Rule
from .rules import catalog as catalog_rules

if TYPE_CHECKING:
    import pystac
    from typing_extensions import Unpack
    from upath import UPath

    from geosave.geodata.products.stac.load import StacLoadOptions
    from geosave.geodata.products.stac.stamps import Stamp
    from geosave.geodata.vector.io.geoparquet import GeoParquetWriteOptions
    from geosave.geodata.viz.explore.explorer import Explorer
    from geosave.typing import Dataset, URLPath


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
            >>> from geosave.geodata.vector.rules.catalog import unique_ids
            >>> catalog.stac.validate(unique_ids)
        """
        self._rows.gs.validate(catalog_rules.item_columns, *rules)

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
        from geosave.geodata.stac.catalog.items import items_from_table

        self.validate(catalog_rules.absolute_hrefs)
        return items_from_table(self._rows)

    def to_dataset(
        self,
        *,
        stamps: Sequence[Stamp | str] = (),
        **options: Unpack[StacLoadOptions],
    ) -> Dataset:
        """Load Items onto one grid, allowing at most one named collection.

        A shortcut for `stac.load_dataset(rows.stac.to_items(), ...)`. Use
        `stac.load_native` to group the bands by CRS and resolution.

        Args:
            stamps: Stamps in execution order, each a callable or its name
                in `stac.stamps.STAMPS`.
            **options: Options of `odc.stac.load`, such as `geobox`, `like`,
                `chunks` and `with_properties`.

        Returns:
            Dataset with the rows' bands and any requested metadata.

        Raises:
            VectorValidationError: The rows lack Item columns or absolute
                asset hrefs, or name several collections.

        Examples:
            >>> scene = catalog.stac.to_dataset(chunks={}, with_properties=["eo:cloud_cover"])
        """
        from geosave.geodata.products.stac.load import load_dataset
        from geosave.geodata.stac.catalog.items import items_from_table

        self.validate(
            catalog_rules.at_most_one_collection, catalog_rules.absolute_hrefs
        )
        dataset = load_dataset(items_from_table(self._rows), stamps=stamps, **options)
        return cast("Dataset", dataset)

    def explore(
        self,
        *,
        basemap: str | None = None,
        color: str = "tab:blue",
        alpha: float = 0.3,
    ) -> Explorer:
        """Build an Explorer for the Item table and its footprints.

        Check Raster to display an Item on its finest grid. The left
        checkbox controls its footprint independently. To choose bands
        or a different grid before opening, use `.stac.to_dataset()`.

        Args:
            basemap: Basemap under the layers, as `viz.explore.page.map.BASEMAPS` names it.
                None uses the light basemap.
            color: Colour of the footprints.
            alpha: Opacity of footprint fill; 0 draws boundaries only.

        Returns:
            Explorer, shown by a notebook or started with `.serve()`.

        Raises:
            VectorValidationError: The rows are not STAC Items.

        Examples:
            >>> catalog.stac.explore(basemap="Imagery")
            >>> fields.gs.explore() * catalog.stac.explore()
        """
        from matplotlib.colors import to_hex

        from geosave.geodata.viz.explore.explorer import Explorer

        viewer = Explorer(catalogs={"Items": self._rows}, basemap=basemap)
        layer = viewer.tables["Items"].footprints
        layer.color = to_hex(color)
        layer.alpha = alpha
        return viewer

    def to_geoparquet(
        self,
        path: URLPath,
        *,
        collections: Iterable[pystac.Collection] | None = None,
        overwrite: bool = False,
        **options: Unpack[GeoParquetWriteOptions],
    ) -> UPath:
        """Write the Items to one stac-geoparquet file.

        Collection definitions and absolute asset hrefs are preserved.

        Args:
            path: Output path or URL ending in `.parquet` or `.geoparquet`.
            collections: Additional Collection definitions. Definitions of
                the same ID must agree with the table's own.
            overwrite: Replace an existing file when true.
            **options: GeoParquet/storage options. STAC encoding requires WKB
                geometry, a bbox and no serialized pandas index.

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
        from geosave.geodata.vector.io import stac_geoparquet

        return stac_geoparquet.write_stac_geoparquet(
            self._rows,
            path,
            collections=collections,
            overwrite=overwrite,
            **options,
        )
