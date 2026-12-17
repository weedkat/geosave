from datetime import datetime

import dask.array as da
import dask.config
import numpy as np
import pytest
import xarray as xr
from dask.delayed import delayed
from odc.geo.geobox import GeoBox
from odc.geo.xr import xr_coords

import geosave as gs
from geosave.geodata.io.openers import open_raster
from geosave.geodata.raster.sampling.temporal import stack_temporal
from geosave.geodata.utils.datetime import DateRange
from geosave.ml.pipeline.prediction.regression import RegressionOutput
from geosave.ml.pipeline.prediction.segmentation import SegmentationOutput
from tests.geodata.conftest import _refuse

GRID = GeoBox.from_bbox(
    (500_000.0, 9_000_000.0, 500_060.0, 9_000_060.0), crs="EPSG:32749", shape=(6, 6)
)
MONTHS: list[DateRange | None] = [
    (datetime(2024, 1, 1), datetime(2024, 1, 31)),
    (datetime(2024, 2, 1), datetime(2024, 2, 29)),
]


def build_classes(value: int) -> xr.DataArray:
    """One temporal group's int32 class IDs on GRID, nodata -1 in its first row."""
    coords = dict(xr_coords(GRID, always_yx=True))
    pixels = np.full(GRID.shape, value, dtype="int32")
    pixels[0] = -1

    class_ids = xr.DataArray(pixels, dims=("y", "x"), coords=coords).gs.write_nodata(-1)

    return class_ids.rename("class_id")


def segmentation(class_ids: xr.DataArray) -> SegmentationOutput:
    """Give each expected class the highest logit, keeping missing rows lazy."""
    class_map = {i: str(i) for i in range(5)}
    # A logit of 2 against four zeros clears the default 0.5 cutoff.
    scores = [2 * (class_ids == i).astype("float32") for i in class_map]
    logits = xr.concat(scores, dim="band").where(class_ids != -1)
    return SegmentationOutput(logits=logits, class_map=class_map, nodata=-1)


def test_each_temporal_group_is_one_item_whose_cog_reads_back(tmp_path):
    prediction = stack_temporal([build_classes(1), build_classes(2)], MONTHS)

    catalog = segmentation(prediction).publish(tmp_path)

    assert catalog.id.tolist() == ["20240101", "20240201"]
    assert catalog.end_datetime.dt.strftime("%Y-%m-%d").tolist() == [
        "2024-01-31",
        "2024-02-29",
    ]

    href = catalog.iloc[1].stac.to_item().assets["class_id"].href
    cog = open_raster(href).compute()
    np.testing.assert_array_equal(cog.class_id.values, prediction.isel(time=1).values)
    assert cog.class_id.gs.nodata == -1
    assert cog.gs.geobox == GRID


def test_regression_preserves_each_named_variable_as_an_asset(tmp_path):
    values = stack_temporal([build_classes(1)], MONTHS[:1]).astype("float32")
    output = RegressionOutput(
        estimates=xr.Dataset({"height": values, "mass": values * 2})
    )

    catalog = output.publish(tmp_path)

    assert set(catalog.iloc[0].stac.to_item().assets) == {"height", "mass"}


def test_same_day_groups_need_distinct_ids_before_reading_pixels(tmp_path):
    morning = datetime(2024, 1, 1, 6)
    evening = datetime(2024, 1, 1, 18)
    prediction = stack_temporal(
        [build_classes(1).chunk(), build_classes(2).chunk()],
        [(morning, morning), (evening, evening)],
    )
    data = segmentation(prediction)

    with dask.config.set(scheduler=_refuse), pytest.raises(ValueError, match="id"):
        data.publish(tmp_path, overwrite=True)

    assert not list(tmp_path.iterdir())

    catalog = data.publish(tmp_path, id_template="{start:%Y%m%dT%H%M%S}")

    assert catalog.id.tolist() == ["20240101T060000", "20240101T180000"]
    loaded = catalog.stac.to_dataset(geobox=GRID)
    np.testing.assert_array_equal(loaded.class_id.values, prediction.values)


def test_unrepresentable_catalog_fails_before_pixels_or_assets(tmp_path):
    prediction = stack_temporal(
        [build_classes(1).chunk(), build_classes(2).chunk()], MONTHS
    )
    tags = np.array([1, "one"], dtype=object)
    prediction = prediction.assign_coords(
        tag=("time", tags, {"stac_property": "custom:tag"})
    )

    with dask.config.set(scheduler=_refuse), pytest.raises(ValueError):
        segmentation(prediction).publish(tmp_path)

    assert not list(tmp_path.iterdir())


def test_failed_replacement_and_retry_preserve_the_previous_catalog(tmp_path):
    original = stack_temporal([build_classes(1), build_classes(2)], MONTHS)
    previous = segmentation(original).publish(tmp_path)
    path = tmp_path / "catalog.parquet"

    @delayed
    def unavailable():
        raise RuntimeError("February pixels unavailable")

    february = build_classes(4)
    february.data = da.from_delayed(unavailable(), shape=GRID.shape, dtype="int32")
    interrupted = stack_temporal([build_classes(3), february], MONTHS)

    with pytest.raises(RuntimeError, match="February pixels unavailable"):
        segmentation(interrupted).publish(tmp_path, overwrite=True)

    loaded = gs.open_vector(path).stac.to_dataset(geobox=GRID)
    np.testing.assert_array_equal(loaded.class_id.values, original.values)

    replacement = stack_temporal([build_classes(3), build_classes(4)], MONTHS)
    segmentation(replacement).publish(tmp_path, overwrite=True)

    current = gs.open_vector(path)
    assert current.id.tolist() == previous.id.tolist()

    loaded = current.stac.to_dataset(geobox=GRID)
    np.testing.assert_array_equal(loaded.class_id.values, replacement.values)

    retained = previous.stac.to_dataset(geobox=GRID)
    np.testing.assert_array_equal(retained.class_id.values, original.values)


def test_a_timeless_prediction_is_refused(tmp_path):
    with pytest.raises(ValueError, match="needs a date"):
        segmentation(build_classes(1)).publish(tmp_path)


def test_an_existing_file_is_not_overwritten(tmp_path):
    prediction = stack_temporal([build_classes(1)], MONTHS[:1])
    segmentation(prediction).publish(tmp_path)

    with pytest.raises(FileExistsError):
        segmentation(prediction).publish(tmp_path)
