"""Geometry, observation time and rasterization checks for vector features."""

from __future__ import annotations

from collections.abc import Sequence

import geopandas as gpd
import pandas as pd
from odc.geo.crs import CRS
from odc.geo.geobox import GeoBox
from shapely.validation import explain_validity

from geosave.errors import VectorValidationError
from geosave.geodata.conventions import TIME_COORDINATE
from geosave.geodata.vector.utils.time import parse_timespans

from . import Rule


def valid_geometry(rows: gpd.GeoDataFrame) -> None:
    """Require a present, nonempty, valid geometry in every row, without repairing it.

    Raises:
        VectorValidationError: A geometry is missing, empty or invalid; the
            error names its rows.
    """
    geometry = rows.geometry
    missing = geometry.isna()
    if missing.any():
        raise VectorValidationError.at_rows(
            rows,
            missing,
            "geometry is missing",
            fix="Supply a geometry or remove the rows.",
        )

    empty = geometry.is_empty
    if empty.any():
        raise VectorValidationError.at_rows(
            rows,
            empty,
            "geometry is empty",
            fix="Supply a nonempty geometry or remove the rows.",
        )

    invalid = ~geometry.is_valid
    if invalid.any():
        reason = explain_validity(geometry.loc[invalid].iloc[0])
        raise VectorValidationError.at_rows(
            rows,
            invalid,
            f"geometry is invalid ({reason})",
            fix="Repair it, for example with rows.make_valid(), before this operation.",
        )


def rasterizable(
    grid: GeoBox, columns: Sequence[str], *, time: str | None = None
) -> Rule:
    """Require numeric columns that can become variables on the target grid."""

    def check(rows: gpd.GeoDataFrame) -> None:
        if grid.crs is None:
            raise VectorValidationError("rasterize needs a target grid with a CRS")
        if isinstance(columns, str) or len(columns) == 0:
            raise VectorValidationError(
                "Pass one or more column names, e.g. columns=['value']"
            )

        column_dtypes = rows.dtypes[list(columns)]
        if not column_dtypes.index.is_unique:
            raise VectorValidationError("Raster variable names must be unique")

        coordinate_names = {*grid.dimensions, "spatial_ref"}
        if time is not None:
            coordinate_names.add(TIME_COORDINATE)

        for name, dtype in column_dtypes.items():
            if name in coordinate_names:
                raise VectorValidationError(
                    f"Column {name!r} would replace a raster coordinate"
                )
            if dtype.kind not in "biuf":
                raise VectorValidationError(
                    f"rasterize needs numeric columns, got {name!r}"
                )

    return check


def valid_timespan(rows: gpd.GeoDataFrame) -> None:
    """Validate any supplied datetime and interval bounds.

    Undated rows pass; they are timeless.

    Raises:
        VectorValidationError: A time does not parse, a period states one
            bound, ends before it starts, or does not contain its datetime.
    """
    parse_timespans(rows, strict=True)


def wgs84_compatible(rows: gpd.GeoDataFrame) -> None:
    """Require geometry readable as WGS84.

    A row loses its table's CRS, even in a STAC catalog. Reproject the
    table to WGS84 before selecting a row. Coordinates outside longitude
    and latitude ranges can be detected after selection, but a row alone
    cannot distinguish degrees from small projected coordinates.

    Raises:
        VectorValidationError: The rows state another CRS, or state none and
            have coordinates outside longitude and latitude ranges.
    """
    if rows.crs is not None:
        if CRS(rows.crs) == CRS("EPSG:4326"):
            return
        raise VectorValidationError.at_rows(
            rows,
            pd.Series(True, index=rows.index),
            f"geometry is in {rows.crs}, not WGS84",
            fix="Reproject first: rows.to_crs('EPSG:4326').",
        )

    west, south, east, north = rows.total_bounds
    outside = west < -180 or east > 180 or south < -90 or north > 90
    if outside:
        raise VectorValidationError.at_rows(
            rows,
            pd.Series(True, index=rows.index),
            "geometry has coordinates outside longitude and latitude ranges; a "
            "row loses its table's CRS",
            fix="Reproject the table to WGS84 before selecting the row: "
            "rows.to_crs('EPSG:4326').iloc[i].",
        )
