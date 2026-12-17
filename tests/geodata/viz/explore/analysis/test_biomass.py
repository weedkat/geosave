"""Check what each point on a biomass time series measures."""

import geopandas as gpd
import numpy as np
import pytest
from odc.geo.geobox import GeoBox
from shapely.geometry import Polygon, box

from geosave.geodata.viz.explore.analysis.biomass import measure_biomass
from tests.conftest import build_dataarray


def test_coverage_includes_unmapped_area_and_mean_keeps_valid_zero():
    grid = GeoBox.from_bbox(
        (500000, 9260000, 500200, 9260200), crs=32748, resolution=100
    )
    raw = build_dataarray([[0, 40], [-9999, 20]], grid, dims=("y", "x"), nodata=-9999)
    # The district extends half a cell west of the mosaic and includes
    # only the western half of its eastern column.
    district = gpd.GeoDataFrame(
        geometry=[box(499950, 9260000, 500150, 9260200)], crs=32748
    )
    result = measure_biomass(raw.gs.mask_and_scale(), district.to_crs(4326))

    assert result.polygon_ha == pytest.approx(4.0)
    assert result.observed_ha == pytest.approx(2.0)
    assert result.coverage == pytest.approx(0.5)
    assert result.mean == pytest.approx((0.0 + 0.5 * 40 + 0.5 * 20) / 2.0)


def test_coverage_and_density_weight_geographic_rows_by_spherical_area():
    grid = GeoBox.from_bbox((0, 40, 20, 60), crs=4326, resolution=10)
    pixels = [[100.0, 100.0], [10.0, np.nan]]
    density = build_dataarray(pixels, grid, dims=("y", "x"))
    district = gpd.GeoDataFrame(geometry=[box(0, 40, 30, 60)], crs=4326)

    result = measure_biomass(density, district)

    south, north = np.diff(np.sin(np.deg2rad([40, 50, 60])))
    observed = 2 * north + south
    district_ha = 6378137**2 * np.deg2rad(30) * (north + south) / 1e4
    assert result.polygon_ha == pytest.approx(district_ha)
    assert result.coverage == pytest.approx(observed / (3 * (north + south)))
    assert result.mean == pytest.approx((2 * 100 * north + 10 * south) / observed)


def test_diagonal_through_grid_corners_does_not_lose_a_cell():
    grid = GeoBox.from_bbox((15, 52, 16, 53), crs=4326, shape=(10, 10), tight=True)
    density = build_dataarray(np.ones((10, 10)), grid, dims=("y", "x"))
    triangle = Polygon([(15, 52), (16, 53), (15, 53)])
    district = gpd.GeoDataFrame(geometry=[triangle], crs=4326)

    assert measure_biomass(density, district).coverage == pytest.approx(1.0)


def test_gaps_read_only_intersecting_chunks():
    reads = set()

    def record(block, block_id):
        reads.add(block_id)
        return block

    grid = GeoBox.from_bbox((0, 0, 4, 4), crs=32748, resolution=1)
    density = build_dataarray(np.full((4, 4), np.nan), grid, dims=("y", "x"))
    density = density.chunk({"y": 2, "x": 2})
    density.data = density.data.map_blocks(record, meta=np.empty(0))
    districts = gpd.GeoDataFrame(
        geometry=[box(6, 6, 7, 7), box(0.2, 2.1, 1.7, 3.9)], crs=32748
    )

    outside = measure_biomass(density, districts.iloc[[0]])
    assert reads == set()
    assert outside.coverage == 0
    assert np.isnan(outside.mean)

    missing = measure_biomass(density, districts.iloc[[1]])
    assert reads == {(0, 0)}
    assert missing.coverage == 0
    assert np.isnan(missing.mean)
