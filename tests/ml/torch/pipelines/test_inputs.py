"""Prediction requests describe an area or supply observations directly."""

from inspect import Parameter, signature

import geopandas as gpd
import pytest
from odc.geo.geom import BoundingBox
from pydantic import ValidationError
from shapely import Point, box

import geosave as gs
from geosave.ml.torch import (
    ClassificationInput,
    ClassificationPipeline,
    RegressionInput,
    RegressionPipeline,
    SegmentationInput,
    SegmentationPipeline,
)
from geosave.utils.timespan import Timespan
from tests.geodata.raster.scene import build_scene


@pytest.mark.parametrize(
    "pipeline_type", [SegmentationPipeline, RegressionPipeline, ClassificationPipeline]
)
def test_pipeline_keywords_match_the_input_schema(pipeline_type):
    call = signature(pipeline_type.__call__, eval_str=True)
    assert call.return_annotation is pipeline_type.output_type
    for name, parameter in call.parameters.items():
        if name != "self":
            assert parameter.kind is Parameter.KEYWORD_ONLY
    for name, field in pipeline_type.input_type.model_fields.items():
        parameter = call.parameters[name]
        assert parameter.annotation == field.annotation
        assert parameter.default == field.default


@pytest.mark.parametrize(
    "input_type", [SegmentationInput, RegressionInput, ClassificationInput]
)
def test_input_preserves_supplied_observations(input_type):
    scene = build_scene()
    rasters = {"optical": scene, "quality": scene.red}

    assert input_type(rasters=rasters).rasters is rasters
    assert input_type(rasters=scene).rasters is scene


@pytest.mark.parametrize(
    "input_type", [SegmentationInput, RegressionInput, ClassificationInput]
)
def test_projected_bbox_keeps_its_crs_and_covers_the_requested_month(input_type):
    bounds = BoundingBox(500_000, 0, 500_100, 100, crs="EPSG:32633")
    region = input_type(bbox=bounds, timespan="2024-02").to_region()

    assert region.extent.boundingbox == bounds
    assert region.timespan == Timespan.parse("2024-02")


@pytest.mark.parametrize(
    "input_type", [SegmentationInput, RegressionInput, ClassificationInput]
)
def test_dates_cannot_override_a_region_or_filter_supplied_observations(input_type):
    scene = build_scene()
    with pytest.raises(ValidationError, match="timespan"):
        input_type(region=scene.gs.region, timespan="2025-06")
    with pytest.raises(ValidationError, match="timespan"):
        input_type(rasters=scene, timespan="2025-06")
    with pytest.raises(ValidationError, match="exactly one"):
        input_type(place="Davis", bbox=(-122, 38, -121, 39))
    with pytest.raises(ValidationError, match="at least one"):
        input_type(rasters={})


@pytest.mark.parametrize(
    "input_type", [SegmentationInput, RegressionInput, ClassificationInput]
)
def test_place_search_is_deferred_until_region_resolution(input_type, monkeypatch):
    queries = []
    boundary = box(-121.82, 38.52, -121.79, 38.55)

    def search_places(query):
        queries.append(query)
        return gpd.GeoDataFrame(geometry=[boundary], crs="EPSG:4326")

    monkeypatch.setattr(f"{input_type.__module__}.search_places", search_places)
    with pytest.raises(ValidationError, match="timespan"):
        input_type(place="Davis", timespan="2025/2024")

    data = input_type(place="Davis", timespan="2025-06")
    assert not queries

    region = data.to_region()
    assert queries == ["Davis"]
    assert region.extent.geom.equals(boundary)
    assert (
        region.timespan
        == gs.GeoRegion.from_geometry(boundary, timespan="2025-06").timespan
    )


@pytest.mark.parametrize(
    ("geometries", "message"),
    [
        ([], "No place"),
        ([box(0, 0, 1, 1), box(0, 0, 2, 2)], "Multiple places"),
        ([Point(0, 0)], "no area boundary"),
    ],
)
@pytest.mark.parametrize(
    "input_type", [SegmentationInput, RegressionInput, ClassificationInput]
)
def test_place_requires_one_unambiguous_area(
    input_type, monkeypatch, geometries, message
):
    places = gpd.GeoDataFrame(geometry=geometries, crs="EPSG:4326")
    monkeypatch.setattr(f"{input_type.__module__}.search_places", lambda query: places)

    with pytest.raises(ValueError, match=message):
        input_type(place="Menteng").to_region()
