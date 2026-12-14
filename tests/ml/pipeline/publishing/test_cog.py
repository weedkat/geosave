from datetime import datetime

import dask.array as da
import dask.config
import geopandas as gpd
import numpy as np
import pytest
import xarray as xr
from dask.delayed import delayed
from odc.geo.geobox import GeoBox
from odc.geo.xr import xr_coords

import geosave as gs
from geosave.geodata.io.openers import open_raster
from geosave.geodata.raster.sampling.temporal import stack_samples
from geosave.geodata.utils.datetime import DateRange
from geosave.ml.pipeline.publishing.cog import CogPublisher
from geosave.ml.pipeline.typing import PipelineData
from tests.geodata.conftest import _refuse

GRID = GeoBox.from_bbox(
    (500_000.0, 9_000_000.0, 500_060.0, 9_000_060.0), crs="EPSG:32749", shape=(6, 6)
)
MONTHS: list[DateRange | None] = [
    (datetime(2024, 1, 1), datetime(2024, 1, 31)),
    (datetime(2024, 2, 1), datetime(2024, 2, 29)),
]


def publish(prediction: xr.Dataset, destination) -> PipelineData:
    data = PipelineData(prediction=prediction)

    return CogPublisher()(data, destination=destination)


def test_vector_predictions_are_rejected_before_publication(tmp_path):
    areas = gpd.GeoDataFrame(geometry=[GRID.extent.geom], crs=GRID.crs)
    with pytest.raises(TypeError, match="raster Dataset"):
        CogPublisher()(PipelineData(prediction=areas), destination=tmp_path)
    assert not list(tmp_path.iterdir())


def build_classes(value: int) -> xr.Dataset:
    """One sample's int32 class IDs on GRID, nodata -1 in its first row."""
    coords = dict(xr_coords(GRID, always_yx=True))
    pixels = np.full(GRID.shape, value, dtype="int32")
    pixels[0] = -1

    class_ids = xr.DataArray(pixels, dims=("y", "x"), coords=coords).gs.write_nodata(-1)

    return class_ids.to_dataset(name="class_id")


def test_each_sample_is_one_item_whose_cog_reads_back(tmp_path):
    prediction = stack_samples([build_classes(1), build_classes(2)], MONTHS)

    catalog = publish(prediction, tmp_path).metadata["catalog"]

    assert catalog.id.tolist() == ["20240101", "20240201"]
    assert catalog.end_datetime.dt.strftime("%Y-%m-%d").tolist() == [
        "2024-01-31",
        "2024-02-29",
    ]

    href = catalog.iloc[1].stac.to_item().assets["class_id"].href
    cog = open_raster(href).compute()
    np.testing.assert_array_equal(
        cog.class_id.values, prediction.class_id.isel(time=1).values
    )
    assert cog.class_id.gs.nodata == -1
    assert cog.gs.geobox == GRID


def test_same_day_samples_need_distinct_ids_before_reading_pixels(tmp_path):
    morning = datetime(2024, 1, 1, 6)
    evening = datetime(2024, 1, 1, 18)
    prediction = stack_samples(
        [build_classes(1).chunk(), build_classes(2).chunk()],
        [(morning, morning), (evening, evening)],
    )
    data = PipelineData(prediction=prediction)

    with dask.config.set(scheduler=_refuse), pytest.raises(ValueError, match="id"):
        CogPublisher(overwrite=True)(data, destination=tmp_path)

    assert not list(tmp_path.iterdir())

    publisher = CogPublisher(id_template="{start:%Y%m%dT%H%M%S}")
    catalog = publisher(data, destination=tmp_path).metadata["catalog"]

    assert catalog.id.tolist() == ["20240101T060000", "20240101T180000"]
    loaded = catalog.stac.to_dataset(geobox=GRID)
    np.testing.assert_array_equal(loaded.class_id.values, prediction.class_id.values)


def test_unrepresentable_catalog_fails_before_pixels_or_assets(tmp_path):
    prediction = stack_samples(
        [build_classes(1).chunk(), build_classes(2).chunk()], MONTHS
    )
    tags = np.array([1, "one"], dtype=object)
    prediction = prediction.assign_coords(
        tag=("time", tags, {"stac_property": "custom:tag"})
    )

    with dask.config.set(scheduler=_refuse), pytest.raises(ValueError):
        publish(prediction, tmp_path)

    assert not list(tmp_path.iterdir())


def test_failed_replacement_and_retry_preserve_the_previous_catalog(tmp_path):
    original = stack_samples([build_classes(1), build_classes(2)], MONTHS)
    previous = publish(original, tmp_path).metadata["catalog"]
    path = tmp_path / "catalog.parquet"

    @delayed
    def unavailable():
        raise RuntimeError("February pixels unavailable")

    february = build_classes(4)
    february.class_id.data = da.from_delayed(
        unavailable(), shape=GRID.shape, dtype="int32"
    )
    interrupted = stack_samples([build_classes(3), february], MONTHS)
    publisher = CogPublisher(overwrite=True)

    with pytest.raises(RuntimeError, match="February pixels unavailable"):
        publisher(PipelineData(prediction=interrupted), destination=tmp_path)

    loaded = gs.open_vector(path).stac.to_dataset(geobox=GRID)
    np.testing.assert_array_equal(loaded.class_id.values, original.class_id.values)

    replacement = stack_samples([build_classes(3), build_classes(4)], MONTHS)
    publisher(PipelineData(prediction=replacement), destination=tmp_path)

    current = gs.open_vector(path)
    assert current.id.tolist() == previous.id.tolist()

    loaded = current.stac.to_dataset(geobox=GRID)
    np.testing.assert_array_equal(loaded.class_id.values, replacement.class_id.values)

    retained = previous.stac.to_dataset(geobox=GRID)
    np.testing.assert_array_equal(retained.class_id.values, original.class_id.values)


def test_a_timeless_prediction_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no time dimension"):
        publish(build_classes(1), tmp_path)


def test_an_existing_file_is_not_overwritten(tmp_path):
    prediction = stack_samples([build_classes(1)], MONTHS[:1])
    publish(prediction, tmp_path)

    with pytest.raises(FileExistsError):
        publish(prediction, tmp_path)
