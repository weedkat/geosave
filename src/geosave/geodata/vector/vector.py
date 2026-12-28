"""The `gs` accessor for placing, dating, rasterizing and writing features."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import geopandas as gpd
import pandas as pd
import xarray as xr
from odc.geo.crs import CRS as OdcCRS
from odc.geo.geom import Geometry

from geosave.errors import VectorValidationError
from geosave.geodata.conventions import TIME_COORDINATE
from geosave.utils.timespan import Timespan

from .rules import Rule
from .rules import features as feature_rules
from .transform.zonal_stats import AreaUnit, zonal_stats
from .utils.time import parse_timespans

if TYPE_CHECKING:
    import holoviews as hv
    from odc.geo.geobox import GeoBox
    from typing_extensions import Unpack
    from upath import UPath

    from geosave.geodata.viz.explore.explorer import Explorer
    from geosave.typing import Dataset, Raster, StorageOptions, URLPath

    from geosave.geodata.io.vector.geoparquet import GeoParquetWriteOptions
    from geosave.geodata.io.vector.ogr import OGRWriteOptions


@pd.api.extensions.register_dataframe_accessor("gs")
class GeoVector:
    """Place, draw and write the features of any GeoDataFrame.

    Native GeoPandas masks select rows. Each operation states the rules it
    needs through `validate`, so an incompatible table raises a
    VectorValidationError naming its rows. A region is one row's:
    `rows.iloc[i].gs.region`, as a STAC Item is one row of a catalog.

    A table of STAC Items is a vector too; its `stac` accessor (`GeoCatalog`)
    converts, loads and writes the Items.

    Raises:
        AttributeError: `data` is not a GeoDataFrame, or has no active
            geometry column.

    Examples:
        >>> fields = gs.open_vector("fields.parquet")
        >>> fields[fields["crop"] == "maize"].gs.footprint
        Geometry(...)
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
        """Check the requested rules. With no rules, check geometry.

        Args:
            *rules: Table rules the operation needs, such as `valid_geometry`
                or `valid_timespan`.

        Raises:
            VectorValidationError: A rule is broken; the error names the row.

        Examples:
            >>> rows.gs.validate(feature_rules.valid_geometry, feature_rules.valid_timespan)
        """
        for rule in rules or (feature_rules.valid_geometry,):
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
        self.validate()
        return Geometry(self._data.geometry.union_all(), crs=self.crs)

    @property
    def timespan(self) -> Timespan | None:
        """Read the time the dated rows cover.

        Timeless and undated rows do not widen it.

        Returns:
            The covered time, or None when no row is dated.

        Raises:
            VectorValidationError: A row's time is incomplete or out of order.

        Examples:
            >>> scenes.gs.timespan.start
            datetime.datetime(2024, 3, 8, 0, 0)
        """
        starts, ends = parse_timespans(self._data, strict=True)
        if starts.isna().all():
            return None
        return Timespan(starts.min().to_pydatetime(), ends.max().to_pydatetime())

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
        basemap: str | None = None,
        height: float = 1.0,
        color: str = "tab:blue",
        alpha: float = 0.3,
    ) -> Explorer:
        """Construct a web map viewer with a sidebar to explore this vector.

        Hovering a feature shows its attributes. Property and date filters
        narrow the table and map. Rows start unselected. Selecting a row
        draws its geometry, including Item footprints for a catalog.
        Use `rows.stac.explore()` to browse the catalog's raster pixels.

        Args:
            basemap: Basemap under the layers, as `viz.explore.page.map.BASEMAPS` names it.
                None uses the light basemap.
            height: Fraction of notebook output height (0 to 1, default 1) or pixels.
            color: Colour of the features.
            alpha: Opacity of polygon fill; 0 draws boundaries only.

        Returns:
            Explorer, shown by a notebook or started with `.serve()`.

        Raises:
            ValueError: The vector has no CRS, holds no geometry, or holds a
                GeometryCollection.

        Examples:
            >>> fields.gs.explore(color="tab:green")
            >>> fields.gs.explore(alpha=0.0, basemap="Imagery")  # boundaries only
        """
        from matplotlib.colors import to_hex

        from geosave.geodata.viz.explore.explorer import Explorer

        viewer = Explorer(
            tables={"Features": self._data}, basemap=basemap, height=height
        )
        layer = viewer.tables["Features"].footprints
        assert layer is not None
        layer.color = to_hex(color)
        layer.alpha = alpha
        return viewer

    def rasterize(
        self,
        grid: GeoBox,
        *,
        columns: Sequence[str],
        time: str | None = None,
        nodata: int | float | None = None,
    ) -> Dataset:
        """Place feature properties on a grid, optionally by observation time.

        Geometries are reprojected to the grid CRS. Points land in the
        containing pixel, polygons cover pixel centres and Rasterio traces
        lines. Within each observation, the last overlapping row with any
        selected value supplies all properties, including missing ones.

        Args:
            grid: Target grid, such as `image.gs.geobox`.
            columns: Numeric properties to include, in order. Use a list
                even for one property. Boolean flags become 0 and 1.
            time: Column of datetimes or ISO 8601 strings. Each distinct
                instant gets a full grid in memory, sorted in UTC order.
                Omit to place all features on one spatial plane.
            nodata: Missing code for uncovered pixels and missing properties.
                Defaults to NaN, promoting integers to floating point. Pass an
                unused integer code to keep integer class IDs in their dtype.

        Returns:
            A Dataset with one variable per property. Supplying `time` adds a
            leading time dimension, even for a single instant.

        Raises:
            VectorValidationError: Geometry, CRS or raster columns are unsuitable.
            ValueError: An observation time is missing or invalid.
            KeyError: A requested column is absent.

        Examples:
            >>> cube = observations.gs.rasterize(
            ...     grid, columns=["value", "uncertainty"], time="datetime"
            ... )
            >>> cube.value.dims
            ('time', 'y', 'x')
            >>> mean = cube.value.mean("time")
            >>> labels = fields.gs.rasterize(grid, columns=["class_id"], nodata=255)
            >>> labels.class_id.dims
            ('y', 'x')
        """
        from .transform.rasterize import rasterize

        self.validate(
            feature_rules.rasterizable(grid, columns, time=time),
            feature_rules.valid_geometry,
        )

        selected_columns = [*columns, self._data.geometry.name]
        features = cast("gpd.GeoDataFrame", self._data[selected_columns])
        target_crs = cast("OdcCRS", grid.crs)
        if self.crs != target_crs:
            features = features.to_crs(target_crs.wkt)

        if time is None:
            return rasterize(features, grid, nodata=nodata)

        observation_times = pd.to_datetime(self._data[time], format="ISO8601", utc=True)
        if observation_times.empty or observation_times.isna().any():
            raise ValueError(
                f"Rasterizing by {time!r} requires a timestamp for every row"
            )

        observations = []
        for instant, rows in features.groupby(observation_times.dt.tz_convert(None)):
            plane = rasterize(cast("gpd.GeoDataFrame", rows), grid, nodata=nodata)
            observations.append(plane.expand_dims({TIME_COORDINATE: [instant]}))

        return cast(
            "Dataset", xr.concat(observations, dim=TIME_COORDINATE, join="exact")
        )

    def zonal_stats(
        self,
        raster: Raster,
        stats: Sequence[str] = ("sum", "mean", "count"),
        *,
        per_area: AreaUnit | None = None,
    ) -> pd.DataFrame:
        """Summarise raster bands inside each polygon.

        Polygons are projected to the raster CRS. exactextract reads the
        windows they touch, excludes declared nodata and weights pixels by
        the fraction covered. Decode packed values before calling.

        Args:
            raster: A single DataArray, a labelled band stack or a Dataset
                with one variable per band. All may have a time axis.
            stats: One or more exactextract operations to apply to every band,
                such as "mean", "quantile(q=0.9)" or "frac" (the share of each
                class).
            per_area: For densities, weight by covered area in this unit.
                For example, with tonnes per hectare and `per_area="ha"`,
                "sum" gives tonnes and "count" gives hectares.

        Returns:
            A DataFrame indexed like the polygons, with one column per band
            and statistic, such as `agb_mean` or `agb_quantile_90`. An unnamed
            single band uses the statistic alone, such as `mean`. A time
            dimension adds a row per observation with index (polygon, time).

        Raises:
            ValueError: `per_area` is set on a projected grid whose units are
                not metres.

        Examples:
            >>> stats = fields.gs.zonal_stats(raster["ndvi"], ["mean"])
            >>> fields.join(stats).gs.explore()
            >>> totals = fields.gs.zonal_stats(biomass, ["sum"], per_area="ha")
        """
        self.validate()

        return zonal_stats(self._data, raster, stats, per_area=per_area)

    def to_geojson(
        self,
        path: URLPath,
        *,
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        **options: Unpack[OGRWriteOptions],
    ) -> UPath:
        """Write this vector as one GeoJSON file.

        GeoJSON states coordinates in WGS84, so a projected vector is
        reprojected on the way out. Reach for `to_geopackage` or
        `to_geoparquet` to keep the vector's own CRS.

        Args:
            path: Output path or URL ending in `.geojson` or `.json`.
            overwrite: Replace an existing file when true.
            storage_options: Filesystem options merged into the destination UPath.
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

        return ogr.write_geojson(
            self._data,
            path,
            overwrite=overwrite,
            storage_options=storage_options,
            **options,
        )

    def to_geopackage(
        self,
        path: URLPath,
        *,
        layer: str | None = None,
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        **options: Unpack[OGRWriteOptions],
    ) -> UPath:
        """Write a GeoPackage containing this vector as its only layer.

        Args:
            path: Output path or URL ending in `.gpkg`.
            layer: Layer name. None names the layer after the file stem.
            overwrite: Replace the entire file, including all existing layers.
            storage_options: Filesystem options merged into the destination UPath.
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
            self._data,
            path,
            layer=layer,
            overwrite=overwrite,
            storage_options=storage_options,
            **options,
        )

    def to_geoparquet(
        self,
        path: URLPath,
        *,
        overwrite: bool = False,
        storage_options: StorageOptions | None = None,
        **options: Unpack[GeoParquetWriteOptions],
    ) -> UPath:
        """Write features to one GeoParquet file with GeoPandas encoding.

        Args:
            path: Output path or URL ending in `.parquet` or `.geoparquet`.
            overwrite: Replace an existing file when true.
            storage_options: Filesystem options merged into the destination UPath.
            **options: GeoParquet write options.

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
            self._data,
            path,
            overwrite=overwrite,
            storage_options=storage_options,
            **options,
        )
