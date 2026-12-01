"""The `stac` accessor of a GeoDataFrame: convert, load and write its STAC Items."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, cast

import geopandas as gpd
import pandas as pd

from .rules import Rule
from .rules.catalog import one_collection, stac_items

if TYPE_CHECKING:
    import pystac
    from typing_extensions import Unpack
    from upath import UPath

    from geosave.geodata.typing import Dataset
    from geosave.geodata.io.storage import Location
    from geosave.geodata.io.vector.geoparquet import GeoParquetWriteOptions
    from geosave.geodata.stac.load import StacLoadOptions
    from geosave.geodata.stac.stamps import Stamp
    from geosave.geodata.viz.explore.explorer import Explorer


class GeoCatalog:
    """Convert, load and write the STAC Items of a GeoDataFrame.

    Every operation first requires `stac_items`, then the rules it adds, so a
    table that is not an Item table raises a VectorValidationError naming the
    missing columns. Its Collection definitions travel in
    `attrs["stac-geoparquet"]`. The table is still a vector: its `gs`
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
        """Require STAC Item rows, then every rule.

        Args:
            *rules: Rules the operation adds, such as `one_collection`.

        Raises:
            VectorValidationError: A rule is broken; the error names the rows.

        Examples:
            >>> catalog.stac.validate(stac_collections)
        """
        self._rows.gs.validate(stac_items, *rules)

    @property
    def collections(self) -> dict[str, pystac.Collection]:
        """Return the Collections the table's footer metadata holds, by id.

        Raises:
            VectorValidationError: The rows are not STAC Items.
        """
        from geosave.geodata.stac.catalog.collections import read_collections

        self.validate()
        return read_collections(self._rows.attrs)

    def to_items(self) -> list[pystac.Item]:
        """Convert the rows to native pystac Items, ready for `stac.load_dataset`.

        The stac-geoparquet library decodes the rows, and each Item links to
        the Collection the table defines for it.

        Returns:
            One Item per row, in row order, with WGS84 geometry.

        Raises:
            VectorValidationError: The rows are not STAC Items.

        Examples:
            >>> scene = stac.load_dataset(catalog.stac.to_items(), chunks={})
        """
        from stac_geoparquet.arrow import stac_table_to_items

        from geosave.geodata.stac.catalog.items import build_item
        from geosave.geodata.stac.catalog.collections import read_collections
        from geosave.geodata.stac.catalog.layout import to_arrow

        self.validate()
        if self._rows.empty:
            return []
        collections_by_id = read_collections(self._rows.attrs)
        items = []
        for item_dict in stac_table_to_items(to_arrow(self._rows)):
            items.append(build_item(item_dict, collections_by_id))
        return items

    def to_dataset(
        self,
        *,
        stamps: Sequence[Stamp | str] = (),
        **options: Unpack[StacLoadOptions],
    ) -> Dataset:
        """Load one collection's Items onto one grid, as `stac.load_dataset` does.

        A shortcut for `stac.load_dataset(rows.stac.to_items(), ...)`. Use
        `stac.load_native_datasets` on the Items to keep each native grid.

        Args:
            stamps: Stamps in execution order, each a callable or its name
                in `stac.stamps.STAMPS`.
            **options: Options of `odc.stac.load`, such as `geobox`, `like`,
                `chunks` and `with_properties`.

        Returns:
            Dataset with the rows' bands and any requested metadata.

        Raises:
            VectorValidationError: The rows are not STAC Items, or name
                several collections.

        Examples:
            >>> scene = catalog.stac.to_dataset(chunks={}, with_properties=["eo:cloud_cover"])
        """
        from geosave.geodata.stac.load import load_dataset

        self.validate(one_collection)
        dataset = load_dataset(self.to_items(), stamps=stamps, **options)
        return cast("Dataset", dataset)

    def explore(
        self,
        *,
        column: str | None = None,
        basemap: str | None = None,
        color: str = "tab:blue",
        alpha: float = 0.3,
    ) -> Explorer:
        """Construct a web map viewer of the Items: footprints, and each row's rasters.

        It browses the rows as `rows.gs.explore()` does; the Raster control
        also opens a row's raster assets, lazily.

        Args:
            column: Column that colours the footprints, or None for one colour.
            basemap: Basemap under the layers, as `viz.explore.page.map.BASEMAPS` names it.
                None uses the light basemap.
            color: Colour of every footprint when no column colours them.
            alpha: Opacity of footprint fill; 0 draws boundaries only.

        Returns:
            Explorer, shown by a notebook or started with `.serve()`.

        Raises:
            VectorValidationError: The rows are not STAC Items.
            KeyError: `column` is not a column of the frame.

        Examples:
            >>> catalog.stac.explore(column="eo:cloud_cover")
            >>> fields.gs.explore() * catalog.stac.explore()
        """
        from matplotlib.colors import to_hex
        from geosave.geodata.viz.explore.explorer import Explorer

        viewer = Explorer(catalogs={"Items": self._rows}, basemap=basemap)
        layer = viewer.rasters.tables["Items"].footprints
        layer.column = column
        layer.color = to_hex(color)
        layer.alpha = alpha
        return viewer

    def to_geoparquet(
        self,
        path: Location,
        *,
        collections: Iterable[pystac.Collection] | None = None,
        overwrite: bool = False,
        **options: Unpack[GeoParquetWriteOptions],
    ) -> UPath:
        """Write the Items to one stac-geoparquet file.

        Collection definitions and absolute asset hrefs are preserved.

        Args:
            path: Output path or URL ending in `.parquet` or `.geoparquet`.
            collections: Override the table's Collection definitions by id.
                None preserves them.
            overwrite: Replace an existing file when true.
            **options: GeoParquet/storage options. STAC encoding requires WKB
                geometry, a bbox and no serialized pandas index.

        Returns:
            UPath of the file, carrying its filesystem options.

        Raises:
            FileExistsError: The path exists and overwrite is false.
            VectorValidationError: The rows are not STAC Items, or name a
                collection no definition covers.
            ValueError: Options conflict with the STAC encoding.
            TypeError: An option is unsupported or repeated.

        Examples:
            >>> catalog.stac.to_geoparquet("data/catalog.parquet")
            PosixUPath('data/catalog.parquet')
        """
        from geosave.geodata.io.vector import stac_geoparquet

        return stac_geoparquet.write_stac_geoparquet(
            self._rows,
            path,
            collections=collections,
            overwrite=overwrite,
            **options,
        )
