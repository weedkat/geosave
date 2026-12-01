"""The `gs` accessor of any GeoDataFrame: place, date, draw and write its features."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import geopandas as gpd
import pandas as pd
import xarray as xr
from odc.geo.crs import CRS as OdcCRS
from odc.geo.geom import Geometry

from geosave.geodata.errors import VectorValidationError

from .rules import Rule
from .rules.vector import dated, valid_geometry
from .utils.time import parse_timespans

if TYPE_CHECKING:
    import holoviews as hv
    from typing_extensions import Unpack
    from upath import UPath
    from geosave.geodata.io.storage import Location
    from geosave.geodata.io.vector.ogr import OGRWriteOptions
    from geosave.geodata.io.vector.geoparquet import GeoParquetWriteOptions

    from geosave.geodata.core.region import GeoRegion
    from geosave.geodata.utils.datetime import DateRange
    from geosave.geodata.viz.explore.explorer import Explorer


class GeoVector:
    """Place, draw and write the features of any GeoDataFrame.

    Native GeoPandas masks select rows. Each operation states the rules it
    needs through `validate`, so an incompatible table raises a
    VectorValidationError naming its rows. The region combines footprint and
    timespan without opening assets.

    A table of STAC Items is a vector too; its `stac` accessor (`GeoCatalog`)
    converts, loads and writes the Items.

    Raises:
        AttributeError: `data` is not a GeoDataFrame, or has no active
            geometry column.

    Examples:
        >>> fields = gs.open_vector("fields.parquet")
        >>> fields[fields["crop"] == "maize"].gs.region
        GeoRegion(...)
    """

    def __init__(self, data: pd.DataFrame) -> None:
        """Bind the accessor to one GeoDataFrame.

        Args:
            data: GeoDataFrame with an active geometry column.

        Raises:
            AttributeError: The input is not a GeoDataFrame or has no active
                geometry column.
        """
        # pandas reads AttributeError as "this object has no such accessor".
        if not isinstance(data, gpd.GeoDataFrame):
            raise AttributeError(
                f"gs reads a GeoDataFrame, got {type(data).__name__}; build one "
                f"with gpd.GeoDataFrame(...)"
            )
        if data.active_geometry_name is None:
            raise AttributeError("gs needs an active geometry column")
        self._data = data

    def validate(self, *rules: Rule) -> None:
        """Require every rule, without changing rows or opening assets.

        Args:
            *rules: Table rules the operation needs, such as `valid_geometry`
                or `dated`.

        Raises:
            VectorValidationError: A rule is broken; the error names the row.

        Examples:
            >>> rows.gs.validate(valid_geometry, dated)
        """
        for rule in rules:
            rule(self._data)

    @property
    def crs(self) -> OdcCRS:
        """Return the coordinate reference system every geometry shares.

        Raises:
            VectorValidationError: The frame declares no CRS.
        """
        if self._data.crs is None:
            raise VectorValidationError(
                "The vector has no CRS. Assign the known coordinate reference "
                "system with frame.set_crs(...); this does not reproject geometries."
            )
        return OdcCRS(self._data.crs)

    @property
    def footprint(self) -> Geometry:
        """Return the union of all geometries in the vector CRS.

        Returns:
            ODC geometry carrying the vector CRS.

        Raises:
            ValueError: The frame holds no row.
        """
        if self._data.empty:
            raise VectorValidationError(
                "An empty vector has no footprint. Select at least one row."
            )
        self.validate(valid_geometry)
        return Geometry(self._data.geometry.union_all(), crs=self.crs)

    @property
    def timespan(self) -> DateRange | None:
        """Return the first and last instant of the dated rows, naive UTC.

        Timeless and undated rows do not widen it.

        Returns:
            The span, or None when no row is dated.

        Raises:
            VectorValidationError: A row's time is incomplete or out of order.

        Examples:
            >>> scenes.gs.timespan
            (Timestamp('2024-03-08 00:00:00'), Timestamp('2024-03-28 00:00:00'))
        """
        self.validate(dated)
        starts, ends = parse_timespans(self._data)
        if starts.isna().all():
            return None
        return starts.min(), ends.max()

    @property
    def region(self) -> GeoRegion:
        """Return the footprint and timespan, without opening assets or inferring a grid.

        Raises:
            VectorValidationError: A geometry is broken, or a row's time is
                incomplete or out of order.
        """
        from geosave.geodata.core.region import GeoRegion

        return GeoRegion(self.footprint, timespan=self.timespan)

    def plot(self, *, color: str = "tab:blue", alpha: float = 0.3) -> hv.Overlay:
        """Draw this vector's geometry in its own coordinates.

        Polygons draw outlined and filled, lines and points in `color`. The
        drawing overlays a raster plot with `*` where both share a CRS.

        Args:
            color: Colour of outlines, lines and points.
            alpha: Opacity of the polygon fill.

        Returns:
            Overlay of one element per geometry type the vector holds.

        Raises:
            ValueError: The vector holds no geometry or a GeometryCollection.

        Examples:
            >>> plots.gs.plot()
            >>> scene.gs.plot() * plots.to_crs(region.crs).gs.plot()
        """
        from geosave.geodata.viz.plot.vector import draw_vector

        return draw_vector(self._data, color=color, alpha=alpha)

    def explore(
        self,
        *,
        column: str | None = None,
        basemap: str | None = None,
        color: str = "tab:blue",
        alpha: float = 0.3,
    ) -> Explorer:
        """Construct a web map viewer with a sidebar to explore this vector.

        Features have hover and click identification. Property and date filters
        narrow the table and map. Rows start unselected. Selecting a row
        draws its geometry. `rows.stac.explore()` also opens Item rasters.

        Args:
            column: Column that colours the features, or None for one colour.
            basemap: Basemap under the layers, as `viz.explore.page.map.BASEMAPS` names it.
                None uses the light basemap.
            color: Colour of every feature when no column colours them.
            alpha: Opacity of polygon fill; 0 draws boundaries only.

        Returns:
            Explorer, shown by a notebook or started with `.serve()`.

        Raises:
            KeyError: `column` is not a column of the frame.
            ValueError: The vector has no CRS, holds no geometry, or holds a
                GeometryCollection.

        Examples:
            >>> fields.gs.explore(column="crop")
            >>> fields.gs.explore(alpha=0.0, basemap="Imagery")  # boundaries only
        """
        from matplotlib.colors import to_hex
        from geosave.geodata.viz.explore.explorer import Explorer

        viewer = Explorer(tables={"Features": self._data}, basemap=basemap)
        layer = viewer.vectors.tables["Features"].footprints
        layer.column = column
        layer.color = to_hex(color)
        layer.alpha = alpha
        return viewer

    def rasterize(self, *args: Any, **kwargs: Any) -> xr.DataArray:
        """Burn geometries or one property onto an exact grid.

        Raises:
            NotImplementedError: Always, until rasterization is rebuilt.
        """
        raise NotImplementedError("rasterize is not rebuilt yet")

    def to_geojson(
        self,
        path: Location,
        *,
        overwrite: bool = False,
        **options: Unpack[OGRWriteOptions],
    ) -> UPath:
        """Write this vector as one GeoJSON file.

        GeoJSON states coordinates in WGS84, so a projected vector is
        reprojected on the way out. Reach for `to_geopackage` or
        `to_geoparquet` to keep the vector's own CRS.

        Args:
            path: Output path or URL ending in `.geojson` or `.json`.
            overwrite: Replace an existing file when true.
            **options: GeoJSON write options.

        Returns:
            Local writes return a PosixUPath; URL writes return a UPath carrying
            its storage options.

        Raises:
            FileExistsError: The path exists and `overwrite` is false.
            ValueError: The suffix is wrong.

        Examples:
            >>> plots.gs.to_geojson("plots.geojson")
            PosixUPath('plots.geojson')
        """
        from geosave.geodata.io.vector import ogr

        return ogr.write_geojson(self._data, path, overwrite=overwrite, **options)

    def to_geopackage(
        self,
        path: Location,
        *,
        layer: str | None = None,
        overwrite: bool = False,
        **options: Unpack[OGRWriteOptions],
    ) -> UPath:
        """Write this vector as one layer in a GeoPackage.

        Args:
            path: Output path or URL ending in `.gpkg`.
            layer: Layer name. None names the layer after the file stem.
            overwrite: Replace an existing file when true.
            **options: GeoPackage write options.

        Returns:
            Local writes return a PosixUPath; URL writes return a UPath carrying
            its storage options.

        Raises:
            FileExistsError: The path exists and `overwrite` is false.
            ValueError: The suffix is wrong.

        Examples:
            >>> plots.gs.to_geopackage("survey.gpkg", layer="plots")
            PosixUPath('survey.gpkg')
        """
        from geosave.geodata.io.vector import ogr

        return ogr.write_geopackage(
            self._data, path, layer=layer, overwrite=overwrite, **options
        )

    def to_geoparquet(
        self,
        path: Location,
        *,
        overwrite: bool = False,
        **options: Unpack[GeoParquetWriteOptions],
    ) -> UPath:
        """Write features to one GeoParquet file with GeoPandas encoding.

        Args:
            path: Output path or URL ending in `.parquet` or `.geoparquet`.
            overwrite: Replace an existing file when true.
            **options: GeoParquet/storage options.

        Returns:
            UPath of the file, carrying its filesystem options.

        Raises:
            FileExistsError: The path exists and overwrite is false.
            VectorValidationError: The rows are, or were, STAC Items, which
                `rows.stac.to_geoparquet` writes.
            TypeError: An option is unsupported or repeated.

        Examples:
            >>> plots.gs.to_geoparquet("plots.parquet", compression="zstd")
            PosixUPath('plots.parquet')
        """
        from geosave.geodata.io.vector import geoparquet

        return geoparquet.write_geoparquet(
            self._data, path, overwrite=overwrite, **options
        )
