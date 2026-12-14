"""A pipeline runs its stages in order: ingestion, preprocessing, then the predictor with the model."""

from dataclasses import replace
from pathlib import Path

import dask.array
import numpy as np
import pytest
import xarray as xr
from huggingface_hub import ModelHubMixin
from odc.geo.xr import xr_zeros

import geosave as gs
from geosave.geodata.products.stac.sentinel.s2_l2a import SCL_CLASS_MAP
from geosave.geodata.region.region import GeoRegion
from geosave.ml import (
    Ingestor,
    MaskAndScale,
    Pipeline,
    Preprocessor,
    SCLCloudMask,
    SelectBands,
)
from geosave.ml.pipeline.prediction.base import Predictor
from geosave.ml.pipeline.preprocessing.steps.base import Step
from geosave.ml.pipeline.publishing.cog import CogPublisher
from geosave.ml.pipeline.typing import PipelineData
from geosave.typing import NamedRasters, URLPath
from tests.geodata.conftest import build_raster
from tests.geodata.products.stac.sentinel.test_s2_l2a import (
    REGION,
    create_region_product,
)


class Elevation(gs.products.RasterProduct):
    """A static collection with a single timeless raster on its own grid."""

    def load(self, region: GeoRegion, *, geobox=None) -> xr.Dataset:
        return build_raster()[["red"]].rename(red="height")[self.bands].chunk()


class TopClass(ModelHubMixin):
    """A framework-free stand-in model: the class every chip scores highest."""

    def __init__(self, class_index: int = 1) -> None:
        self.class_index = class_index


class Constant(Predictor):
    """A framework-free stand-in predictor: every pixel is its model's class."""

    def __init__(
        self,
        *,
        name: str = "class_id",
        freq: str = "D",
        size: int = 1,
    ) -> None:
        self.name = name
        self.freq = freq
        self.size = size

    def __call__(
        self,
        data: PipelineData,
        model: TopClass,
        *,
        device: str,
        dtype: str,
        batch_size: int,
        staging_folder: URLPath | None,
    ) -> PipelineData:
        samples = list(gs.iter_samples(data.rasters, self.freq, size=self.size))
        if not samples:
            raise ValueError("sampling found no complete temporal sample")

        predictions = []
        timespans = []
        for source in gs.RasterChipper(samples, size=1).sources:
            class_ids = xr_zeros(source.geobox, dtype="uint8") + model.class_index
            predictions.append(class_ids.to_dataset(name=self.name))
            timespans.append(source.timespan)

        prediction = gs.stack_samples(predictions, timespans)

        return replace(data, prediction=prediction)


def create_pipeline(ingestor: Ingestor, **sampling) -> Pipeline:
    return Pipeline(
        TopClass(),
        Constant(**sampling),
        ingestor=ingestor,
        publisher=CogPublisher(),
    )


class Record(Step):
    """A step that records the mapping it received."""

    def __call__(self, rasters: NamedRasters) -> NamedRasters:
        self.received = rasters
        return rasters


class Unchanged(Predictor):
    """A stand-in predictor that returns its data as it is."""

    def __call__(
        self,
        data: PipelineData,
        model: TopClass,
        *,
        device: str,
        dtype: str,
        batch_size: int,
        staging_folder: URLPath | None,
    ) -> PipelineData:
        return data


def ingest(ingestor: Ingestor, *, staging_folder: Path | None = None) -> NamedRasters:
    """Return the mapping the preprocessor receives from ingestion over REGION."""
    record = Record()
    pipeline = Pipeline(
        TopClass(),
        Unchanged(),
        preprocessor=Preprocessor([record]),
        ingestor=ingestor,
    )

    pipeline(PipelineData(metadata={"region": REGION}), staging_folder=staging_folder)

    return record.received


def predict(pipeline: Pipeline, staging_folder: Path | None = None) -> xr.Dataset:
    data = pipeline(
        PipelineData(metadata={"region": REGION}), staging_folder=staging_folder
    )

    assert isinstance(data.prediction, xr.Dataset)
    return data.prediction


def test_every_collection_is_one_named_dataset(tmp_path):
    rasters = ingest(
        Ingestor(
            {"s2": create_region_product(tmp_path), "dem": Elevation(bands=["height"])}
        )
    )

    assert list(rasters) == ["s2", "dem"]
    assert list(rasters["s2"].data_vars) == ["B04", "B03", "B02", "SCL"]
    assert isinstance(rasters["s2"], xr.Dataset)


def test_cloud_masks_cannot_overwrite_an_input():
    scene = build_raster()
    with pytest.raises(ValueError, match="'dem'"):
        SCLCloudMask(source="s2", output="dem")({"s2": scene, "dem": scene})


def test_without_a_staging_folder_fetched_datasets_are_loaded_into_memory(tmp_path):
    rasters = ingest(Ingestor({"s2": create_region_product(tmp_path)}))

    assert isinstance(rasters["s2"].B04.data, np.ndarray)


def test_a_staged_tree_reads_only_its_staging_folder(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    expected = ingest(Ingestor({"s2": create_region_product(source)}))

    staged = ingest(
        Ingestor({"s2": create_region_product(source)}), staging_folder=tmp_path / "run"
    )
    # The staged tree must not depend on the acquisitions' files any more.
    for path in source.iterdir():
        path.unlink()

    image = staged["s2"]
    xr.testing.assert_identical(image.compute(), expected["s2"])
    assert isinstance(image.B04.data, dask.array.Array)
    assert image.B04.chunks == ((1, 1), (2, 2), (2, 2))
    assert image.B04.gs.packing.add_offset == -0.1
    assert image.SCL.gs.flags.class_map == SCL_CLASS_MAP
    assert [path.name for path in (tmp_path / "run").iterdir()] == ["rasters.zarr"]


def test_a_staged_tree_is_not_overwritten(tmp_path):
    pipeline = create_pipeline(Ingestor({"s2": create_region_product(tmp_path)}))
    predict(pipeline, staging_folder=tmp_path / "run")

    with pytest.raises(FileExistsError):
        predict(pipeline, staging_folder=tmp_path / "run")


def test_the_staged_tree_keeps_the_collection_time_chunks(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    staged = ingest(
        Ingestor(
            {"s2": create_region_product(source, chunks={"time": -1, "x": 2, "y": 2})}
        ),
        staging_folder=tmp_path / "run",
    )

    assert staged["s2"].B04.chunks == ((2,), (2, 2), (2, 2))


def test_the_prediction_stacks_every_temporal_sample_along_time(tmp_path):
    pipeline = create_pipeline(
        Ingestor({"s2": create_region_product(tmp_path)}), freq="MS"
    )

    prediction = predict(pipeline)

    assert prediction.class_id.dims == ("time", "y", "x")
    assert (prediction.class_id.values == 1).all()
    assert prediction.time.dt.strftime("%Y-%m-%d").values.tolist() == [
        "2024-12-31",
        "2025-01-01",
    ]
    start, end = prediction.gs.timespan
    assert (start.isoformat(), end.isoformat()) == (
        "2024-12-31T00:00:00",
        "2025-01-01T00:00:00",
    )


def test_a_staged_run_equals_the_run_in_memory(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    expected = predict(
        create_pipeline(Ingestor({"s2": create_region_product(source)}), freq="MS")
    )
    pipeline = create_pipeline(
        Ingestor({"s2": create_region_product(source)}), freq="MS"
    )

    prediction = predict(pipeline, staging_folder=tmp_path / "ingest")

    xr.testing.assert_identical(prediction.compute(), expected)
    assert [path.name for path in (tmp_path / "ingest").iterdir()] == ["rasters.zarr"]


def test_a_pipeline_without_temporal_samples_keeps_a_timeless_prediction():
    pipeline = create_pipeline(Ingestor({"dem": Elevation(bands=["height"])}))

    prediction = predict(pipeline)

    assert prediction.class_id.dims == ("y", "x")
    assert prediction.gs.geobox == build_raster().gs.geobox


def test_a_region_without_a_complete_temporal_sample_is_refused(tmp_path):
    pipeline = create_pipeline(
        Ingestor({"s2": create_region_product(tmp_path)}), freq="MS", size=3
    )

    with pytest.raises(ValueError, match="no complete temporal sample"):
        predict(pipeline)


def test_without_ingestion_the_preprocessor_receives_the_supplied_mapping():
    record = Record()
    pipeline = Pipeline(TopClass(), Constant(), preprocessor=Preprocessor([record]))
    scene = build_raster()
    rasters = {"image": scene, "extra": scene}

    pipeline(PipelineData(rasters))

    assert record.received is rasters


def test_a_supplied_dataset_satisfies_its_ingestor_in_band_order():
    s2 = gs.products.Sentinel2L2A(bands=["B04", "B08"])
    record = Record()
    pipeline = Pipeline(
        TopClass(),
        Constant(),
        preprocessor=Preprocessor(
            [SelectBands(bands=s2.bands, targets=["image"]), record]
        ),
        ingestor=Ingestor({"image": s2}),
        publisher=CogPublisher(),
    )
    scene = build_raster().rename(red="B08", nir="B04")
    rasters = {"image": scene.assign(B02=scene.B04), "extra": scene}

    pipeline(PipelineData(rasters))

    assert list(record.received["image"].data_vars) == ["B04", "B08"]
    with pytest.raises(KeyError, match="B08"):
        pipeline(PipelineData({"image": scene[["B04"]]}))


def test_an_ingestor_without_its_dataset_or_a_region_is_refused():
    pipeline = create_pipeline(Ingestor({"dem": Elevation(bands=["height"])}))

    with pytest.raises(KeyError, match="region"):
        pipeline(PipelineData())


def test_the_publisher_catalogs_the_prediction_under_the_destination(tmp_path):
    pipeline = create_pipeline(
        Ingestor({"s2": create_region_product(tmp_path)}), freq="MS"
    )

    data = pipeline(PipelineData(metadata={"region": REGION}))
    assert pipeline.publisher is not None
    published = pipeline.publisher(data, destination=tmp_path / "maps")

    assert published.metadata["catalog"].id.tolist() == ["20241231", "20250101"]
    assert published.metadata["region"] is REGION


def test_hybrid_ingestion_keeps_the_supplied_auxiliary_array_lazy():
    auxiliary = build_raster().red.chunk()
    pipeline = Pipeline(
        TopClass(), Unchanged(), ingestor=Ingestor({"dem": Elevation(bands=["height"])})
    )

    result = pipeline(PipelineData({"aux": auxiliary}, {"region": REGION}))

    assert result.rasters["aux"] is auxiliary
    assert isinstance(result.rasters["dem"].height.data, np.ndarray)


def test_staging_saves_raw_measurements_before_decoding_and_masking(tmp_path):
    pipeline = Pipeline(
        TopClass(),
        Unchanged(),
        ingestor=Ingestor(
            {"s2": create_region_product(tmp_path, bands=["B04", "SCL"])}
        ),
        preprocessor=Preprocessor(
            [
                SCLCloudMask(source="s2", output="clouds"),
                SelectBands(["B04"], targets=["s2"]),
                MaskAndScale(targets=["s2"]),
            ]
        ),
    )
    result = pipeline(
        PipelineData(metadata={"region": REGION}), staging_folder=tmp_path / "run"
    )
    staged = gs.open_raster_tree(tmp_path / "run" / "rasters.zarr")
    assert list(staged.children) == ["s2"]
    raw = staged.children["s2"].to_dataset(inherit=False)
    assert raw.B04.dtype == np.uint16
    assert raw.B04.gs.packing.add_offset == -0.1
    assert raw.SCL.gs.flags.class_map == SCL_CLASS_MAP
    np.testing.assert_array_equal(raw.B04, 2000)
    np.testing.assert_allclose(result.rasters["s2"].B04, 0.1)
    assert result.rasters["clouds"].dtype == bool
    assert list(result.rasters["s2"].data_vars) == ["B04"]
