"""Geographic location and temporal coverage, independent of pixel grids."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Self

import geopandas as gpd
from odc.geo.crs import CRS
from odc.geo.geom import BoundingBox, Geometry
from shapely.geometry.base import BaseGeometry

from geosave.utils.bbox import parse_bbox
from geosave.utils.timespan import SomeTimespan, Timespan

if TYPE_CHECKING:
    from odc.geo import SomeCRS

    from geosave.geodata.region.geocode import Address
    from geosave.geodata.viz.explore.explorer import Explorer

type SomeGeometry = (
    Geometry | BaseGeometry | dict[str, Any] | gpd.GeoDataFrame | gpd.GeoSeries
)


@dataclass(frozen=True, eq=False)
class GeoRegion:
    """Describe a CRS-aware location and optional temporal coverage.

    A region is one place, as a STAC Item is one row of a catalog. Build one
    from coordinates with `from_bbox`, from a geometry with `from_geometry`,
    or from one vector row with `row.gs.region`. For a place name,
    `gs.search_places` returns OpenStreetMap's matching places with their
    outlines, one row each.

    Args:
        extent: ODC geometry with a CRS. Points and polygons retain their
            shape. No pixel grid is inferred.
        timespan: Time the region covers, as `Timespan.parse` reads it. None
            leaves the region timeless.

    Raises:
        ValueError: The geometry has no CRS, is empty or invalid, or a date is
            invalid.

    Examples:
        >>> places = gs.search_places("Menteng, Jakarta")
        >>> menteng = places.iloc[0].gs.region.set_time("2019-08")
    """

    extent: Geometry
    timespan: Timespan | None = None

    def __init__(self, extent: Geometry, timespan: SomeTimespan | None = None) -> None:
        """Check the geometry and read the dates."""
        if extent.crs is None:
            raise ValueError("A region needs a geometry with a CRS.")
        if extent.is_empty or not extent.is_valid:
            raise ValueError("A region needs a valid geometry that is not empty.")

        object.__setattr__(self, "extent", extent)
        object.__setattr__(
            self, "timespan", None if timespan is None else Timespan.parse(timespan)
        )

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
        from geosave.geodata.viz.explore.explorer import Explorer
        from geosave.geodata.viz.explore.layers.vector import VectorLayer

        frame = gpd.GeoDataFrame(geometry=[self.extent.geom], crs=self.crs.wkt)
        return Explorer(
            layers=[VectorLayer(frame, name="Region")], basemap=basemap, height=height
        )

    def reverse_geocode(self) -> Address | None:
        """Name the location at the centroid.

        Sends the centroid, rounded to about 1 km, to OpenStreetMap's Nominatim.

        Returns:
            The address, or None where OpenStreetMap has none.

        Raises:
            geopy.exc.GeopyError: Nominatim cannot be reached or refuses the request.

        Examples:
            >>> region.reverse_geocode().state
            'West Kalimantan'
        """
        from geosave.geodata.region.geocode import reverse_geocode

        longitude, latitude = self.lonlat
        return reverse_geocode(round(latitude, 2), round(longitude, 2))

    def set_time(self, timespan: SomeTimespan | None) -> Self:
        """Return a new region with the same geometry and another timespan.

        Args:
            timespan: Time to cover, as `Timespan.parse` reads it: a date such
                as `"2025-06"`, which covers the whole month, a `"start/end"`
                interval, or a pair of dates or datetimes. None clears it.

        Returns:
            A new region. This one is unchanged.

        Raises:
            ValueError: A date is invalid or the end precedes the start.

        Examples:
            >>> region.set_time("2024-02").timespan.end
            datetime.datetime(2024, 2, 29, 23, 59, 59, 999999)
        """
        return replace(self, timespan=timespan)

    def format(self, template: str, **fields: object) -> str:
        """Format location and time fields with a Python format string.

        Args:
            template: Text containing named replacement fields:
                `lon` and `lat` are centroid coordinates in WGS84 degrees;
                `mgrs` is the 100 km MGRS square of the centroid;
                `epsg` is the integer CRS code, or None if unavailable;
                `width` and `height` are geometry bounds spans in CRS units;
                `start` and `end` are UTC datetimes, available only when the
                region has a timespan. Use numeric formats such as `{lon:.4f}`
                and datetime formats such as `{start:%Y%m%d}`.
            **fields: More fields for the template. They replace the region's
                fields of the same name.

        Returns:
            Text with the fields substituted.

        Raises:
            ValueError: A field is unavailable, or the template or a format
                specification is invalid.

        Examples:
            >>> region = GeoRegion.from_bbox((13, 52, 14, 53), timespan="2025-06")
            >>> region.format("{lat:.2f}_{lon:.2f}_{start:%Y%m%d}")
            '52.50_13.50_20250601'
        """
        longitude, latitude = self.lonlat
        bounds = self.extent.boundingbox
        available: dict[str, object] = {
            "lon": longitude,
            "lat": latitude,
            "mgrs": self.mgrs,
            "epsg": self.crs.epsg,
            "width": bounds.span_x,
            "height": bounds.span_y,
        }
        if self.timespan is not None:
            available["start"], available["end"] = self.timespan
        available.update(fields)

        try:
            return template.format(**available)
        except KeyError as error:
            raise ValueError(
                f"region has no {error.args[0]!r} to format; "
                f"it offers {sorted(available)}"
            ) from None

    @classmethod
    def from_bbox(
        cls,
        bbox: BoundingBox | tuple[float, float, float, float],
        *,
        timespan: SomeTimespan | None = None,
    ) -> Self:
        """Create a region from bounding coordinates.

        Args:
            bbox: ODC BoundingBox in its own CRS, or a WGS84
                `(west, south, east, north)` tuple in degrees. A BoundingBox
                without a CRS is also interpreted as WGS84.
            timespan: Time to cover, as in `set_time`. None is timeless.

        Returns:
            Region whose geometry is the bounding polygon.

        Raises:
            ValueError: WGS84 bounds are out of range or cross the antimeridian,
                south exceeds north, the geometry is invalid or empty, or the
                dates are invalid or reversed.
        """
        in_degrees = (None, "EPSG:4326", "OGC:CRS84")
        if not isinstance(bbox, BoundingBox) or bbox.crs in in_degrees:
            bbox = parse_bbox(bbox)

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
        geometry: SomeGeometry,
        *,
        crs: SomeCRS = "EPSG:4326",
        timespan: SomeTimespan | None = None,
    ) -> Self:
        """Create a region from a shape, or from all features of a table.

        Args:
            geometry: ODC or Shapely geometry, GeoJSON mapping, GeoDataFrame or
                GeoSeries. The features of a table are joined into one shape.
            crs: CRS of a Shapely geometry or GeoJSON mapping. The other inputs
                carry their own.
            timespan: Time to cover, as in `set_time`. None is timeless.

        Returns:
            Region preserving the geometry's shape and CRS.

        Raises:
            ValueError: The geometry has no CRS, or it or a feature is missing,
                empty or invalid.

        Examples:
            >>> boundary = gs.open_vector("khdtk.geojson")
            >>> gs.GeoRegion.from_geometry(boundary, timespan="2023-08")
        """
        if isinstance(geometry, (gpd.GeoDataFrame, gpd.GeoSeries)):
            shapes = geometry.geometry
            # A union leaves these out without an error.
            if shapes.isna().any() or shapes.is_empty.any():
                raise ValueError("A feature has no geometry. Drop or fix its row.")
            geometry = Geometry(shapes.union_all(), geometry.crs)
        elif not isinstance(geometry, Geometry):
            geometry = Geometry(geometry, crs)

        return cls(geometry, timespan)
