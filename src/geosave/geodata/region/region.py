"""Geographic location and temporal coverage, independent of pixel grids."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Self

import shapely
from odc.geo.crs import CRS
from odc.geo.geom import BoundingBox, Geometry
from shapely.geometry.base import BaseGeometry

from geosave.geodata.utils.crs import validate_wgs84_bbox
from geosave.geodata.utils.datetime import DateRange, RegionDatetime, parse_daterange

if TYPE_CHECKING:
    import geopandas as gpd
    from odc.geo import SomeCRS
    from odc.geo.geobox import GeoBox
    from geosave.geodata.region.geocode import Place
    from geosave.geodata.viz.explore.explorer import Explorer

type SomeGeometry = Mapping[str, Any] | str | BaseGeometry | Geometry


@dataclass(frozen=True, eq=False)
class GeoRegion:
    """Describe a CRS-aware location and optional temporal coverage.

    A region is one place, as a STAC Item is one row of a catalog. Build one
    from coordinates with `from_bbox`, from a geometry with `from_geometry`,
    or from one vector row with `row.gs.region`. For a place name,
    `gs.search_places` returns OpenStreetMap's matching places with their
    outlines, one row each.

    Args:
        extent: Nonempty, valid ODC geometry with a CRS. Points and polygons
            retain their shape; no pixel grid is inferred.
        timespan: Inclusive start and end datetimes, a date string or an
            interval as accepted by `set_time`. None leaves the region timeless.

    Examples:
        >>> places = gs.search_places("Menteng, Jakarta")
        >>> menteng = places.iloc[0].gs.region.set_time("2019-08")
    """

    extent: Geometry
    timespan: DateRange | None = None

    def __init__(
        self, extent: Geometry, timespan: RegionDatetime | None = None
    ) -> None:
        """Validate the geometry and resolve the requested dates once."""
        if not isinstance(extent, Geometry):
            raise TypeError("extent must be an odc.geo Geometry; use from_geometry")
        if extent.crs is None:
            raise ValueError("region extent needs a CRS")
        if extent.is_empty or not extent.is_valid:
            raise ValueError("region extent must be nonempty and valid")

        dates = None if timespan is None else parse_daterange(timespan)

        object.__setattr__(self, "extent", extent)
        object.__setattr__(self, "timespan", dates)

    @property
    def crs(self) -> CRS:
        """Return the geometry's coordinate reference system."""
        assert self.extent.crs is not None
        return self.extent.crs

    @property
    def lonlat(self) -> tuple[float, float]:
        """Return the centroid in WGS84 longitude/latitude order."""
        longitude, latitude = self.extent.centroid.to_crs("EPSG:4326").coords[0]
        return float(longitude), float(latitude)

    @property
    def mgrs(self) -> str:
        """Return the 100 km MGRS square holding the centroid, as `33UUU`.

        Sentinel-2 names its tiles by these squares, but its tiles overlap, so
        a product's tile need not be the square of its centroid.
        """
        import mgrs

        longitude, latitude = self.lonlat
        return mgrs.MGRS().toMGRS(latitude, longitude, MGRSPrecision=0)

    def explore(self, *, basemap: str | None = None, height: float = 1.0) -> Explorer:
        """Display the region geometry as a layer in GeoSave's Explorer.

        Args:
            basemap: Explorer basemap name. Defaults to the light basemap.
            height: Fraction of notebook output height (0 to 1, default 1) or pixels.

        Returns:
            An interactive map centered on the region.
        """
        import geopandas as gpd
        from geosave.geodata.viz.explore.explorer import Explorer
        from geosave.geodata.viz.explore.layers.vector import VectorLayer

        frame = gpd.GeoDataFrame(geometry=[self.extent.geom], crs=self.crs.wkt)
        return Explorer(
            layers=[VectorLayer(frame, name="Region")], basemap=basemap, height=height
        )

    def locate(self) -> Place | None:
        """Reverse geocode the centroid through Nominatim.

        May make a network request; results are cached by rounded coordinates.

        Returns:
            Place with the available address fields, or None when the service
            has no result or cannot be reached.
        """
        from geosave.geodata.region.geocode import Place

        longitude, latitude = self.lonlat
        return Place.from_coordinate(latitude, longitude)

    def set_time(self, timespan: RegionDatetime | None) -> Self:
        """Return a new region with the same geometry and another timespan.

        Args:
            timespan: ISO or compact date string (such as "2025-06" or
                "20250601"), a "start/end" interval, a pair of date strings,
                or a pair of datetimes. A partial date covers the entire
                period it names. Strings accept up to six fractional digits.
                Both endpoints are inclusive. None clears the timespan.

        Returns:
            A new region with the same geometry. A DateRange tuple keeps its
            exact endpoints. A month string spans its first day at midnight
            through its last day at 23:59:59.999999.

        Raises:
            TypeError: The input is unsupported or the endpoints mix datetimes
                with and without a timezone.
            ValueError: A date is invalid or the end precedes the start.

        Examples:
            >>> month = region.set_time("2024-02")
            >>> month.timespan
            (datetime.datetime(2024, 2, 1, 0, 0),
             datetime.datetime(2024, 2, 29, 23, 59, 59, 999999))
            >>> region.set_time(month.timespan).timespan == month.timespan
            True
        """
        return replace(self, timespan=timespan)

    def format(self, template: str, *, geobox: GeoBox | None = None) -> str:
        """Format location and time fields with a Python format string.

        Args:
            template: Text containing named replacement fields:
                `lon` and `lat` are centroid coordinates in WGS84 degrees;
                `mgrs` is the 100 km MGRS square of the centroid;
                `epsg` is the integer CRS code, or None if unavailable;
                `width` and `height` are geometry bounds spans in the geometry's
                CRS units, not pixel counts. `start` and `end` are inclusive
                datetimes, available only when the region has a timespan.
                Use numeric formats such as `{lon:.4f}`, datetime formats such
                as `{start:%Y%m%d}`, and `{{` or `}}` for literal braces.
            geobox: Optional grid supplying `epsg`, `width`, and `height`
                instead of the region extent, plus `res` (absolute x-axis
                resolution). Spans and resolution use the grid's CRS units.
                The region still supplies `lon`, `lat`, `start`, and `end`.
                Without a grid, `res` is unavailable.

        Returns:
            Text with the fields substituted.

        Raises:
            ValueError: A field is unavailable, the template is malformed, or
                a format specification is invalid for its value, or the supplied
                grid has no CRS.

        Examples:
            >>> region = GeoRegion.from_geometry("POINT (13 52)", timespan="2025-06")
            >>> region.format("{lat:.2f}_{lon:.2f}_{start:%Y%m%d}")
            '52.00_13.00_20250601'
        """
        longitude, latitude = self.lonlat
        bounds = self.extent.boundingbox
        fields: dict[str, object] = {
            "lon": longitude,
            "lat": latitude,
            "mgrs": self.mgrs,
            "epsg": self.crs.epsg,
            "width": bounds.span_x,
            "height": bounds.span_y,
        }

        if geobox is not None:
            if geobox.crs is None:
                raise ValueError("grid carries no CRS")
            fields.update(
                epsg=geobox.crs.epsg,
                width=geobox.boundingbox.span_x,
                height=geobox.boundingbox.span_y,
                res=abs(geobox.resolution.x),
            )

        if self.timespan is not None:
            fields["start"], fields["end"] = self.timespan

        try:
            return template.format(**fields)
        except KeyError as error:
            raise ValueError(
                f"region has no {error.args[0]!r} to format; it offers {sorted(fields)}"
            ) from None

    @classmethod
    def from_bbox(
        cls,
        bbox: BoundingBox | tuple[float, float, float, float],
        *,
        timespan: RegionDatetime | None = None,
    ) -> Self:
        """Create a region from bounding coordinates.

        Args:
            bbox: ODC BoundingBox in its own CRS, or a WGS84
                `(west, south, east, north)` tuple in degrees. A BoundingBox
                without a CRS is also interpreted as WGS84.
            timespan: Dates accepted by `set_time`. None is timeless.

        Returns:
            Region whose geometry is the bounding polygon.

        Raises:
            ValueError: WGS84 bounds are out of range or cross the antimeridian,
                south exceeds north, the geometry is invalid or empty, or the
                dates are invalid or reversed.
        """
        if not isinstance(bbox, BoundingBox) or bbox.crs is None:
            bbox = BoundingBox(*bbox, crs="EPSG:4326")

        if bbox.crs in ("EPSG:4326", "OGC:CRS84"):
            validate_wgs84_bbox(bbox.bbox)

            # One rectangle would cover the opposite side of the globe.
            if bbox.left > bbox.right:
                raise ValueError(
                    "West exceeds east. Split a region crossing the antimeridian "
                    "into two bounding boxes at 180 degrees."
                )

        return cls.from_geometry(bbox.polygon, timespan=timespan)

    @classmethod
    def from_geometry(
        cls,
        geometry: SomeGeometry | gpd.GeoDataFrame | gpd.GeoSeries,
        *,
        crs: SomeCRS | None = None,
        timespan: RegionDatetime | None = None,
    ) -> Self:
        """Preserve a geometry or union a frame's features, without creating a grid.

        Args:
            geometry: ODC geometry, GeoDataFrame/GeoSeries, GeoJSON geometry
                mapping, WKT string, or Shapely geometry. Frames and series
                must carry a CRS and contain valid, nonempty geometries without
                missing values; their features are unioned.
            crs: CRS of bare geometry inputs (WGS84 when omitted). For inputs
                carrying a CRS, a different CRS must be applied explicitly first.
            timespan: Dates accepted by `set_time`. None is timeless.

        Returns:
            Region preserving the geometry's shape and CRS.

        Raises:
            TypeError: The geometry representation is unsupported.
            ValueError: Geometry is invalid or empty, a frame or series lacks
                a CRS, an explicit CRS conflicts with the existing CRS, or the
                dates are invalid or reversed.
        """
        import geopandas as gpd

        if isinstance(geometry, (gpd.GeoDataFrame, gpd.GeoSeries)):
            shapes = geometry.geometry
            if geometry.crs is None:
                raise ValueError("geometry frame needs a CRS")
            if (
                shapes.empty
                or shapes.isna().any()
                or shapes.is_empty.any()
                or not shapes.is_valid.all()
            ):
                raise ValueError("region extent must be nonempty and valid")
            geometry = Geometry(shapes.union_all(), geometry.crs)
        if isinstance(geometry, Geometry):
            if crs is not None and geometry.crs != CRS(crs):
                raise ValueError(
                    "geometry already has a different CRS; reproject explicitly"
                )
        else:
            geometry = Geometry(_to_shapely(geometry), crs or "EPSG:4326")

        return cls(geometry, timespan=timespan)


def _to_shapely(geometry: Mapping[str, Any] | str | BaseGeometry) -> BaseGeometry:
    """Normalize a bare geometry before assigning the region's CRS."""
    if isinstance(geometry, str):
        try:
            normalized = shapely.from_wkt(geometry)
        except shapely.errors.ShapelyError as error:
            raise ValueError(f"could not parse WKT: {error}") from error
    elif isinstance(geometry, Mapping):
        normalized = shapely.geometry.shape(dict(geometry))
    elif isinstance(geometry, BaseGeometry):
        normalized = geometry
    else:
        raise TypeError(
            "geometry must be GeoJSON, WKT, Shapely, or an ODC Geometry; "
            f"got {type(geometry).__name__}"
        )

    if normalized.is_empty:
        raise ValueError("geometry must not be empty")
    if not normalized.is_valid:
        raise ValueError(
            f"geometry must be valid: {shapely.is_valid_reason(normalized)}"
        )

    return normalized
