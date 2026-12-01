from pathlib import Path

import dask
import numpy as np
import pytest
import yaml
import xarray as xr
from huggingface_hub import ModelHubMixin
from jsonargparse import ArgumentError

from geosave.geodata.core.region import GeoRegion
from odc.geo.xr import xr_zeros
from geosave.ml import (
    Pipeline,
    Preprocessor,
    Publisher,
    RasterIngestor,
    Sentinel2L2AIngestor,
)
from geosave.ml.pipeline.ingestion.sentinel2_l2a import SCL_CLASSES
from geosave.ml.pipeline.preprocessing.steps.mask_and_scale import MaskAndScale
from geosave.ml.pipeline.preprocessing.steps.composite import Composite
from geosave.ml.pipeline.preprocessing.steps.base import Step
from geosave.ml.pipeline.prediction.base import Predictor, stack_samples
from geosave.ml.pipeline.publishing.cog import CogPublisher
from geosave.ml.pipeline.typing import (
    PredictedRaster,
    PredictedGeometries,
    TemporalSamples,
)
from tests.geodata.conftest import build_raster
from tests.ml.pipeline.ingestion.test_sentinel2_l2a import (
    REGION,
    create_region_ingestor,
)


class Elevation(RasterIngestor):
    """A static collection: one timeless raster on its own grid."""

    def __init__(self, name: str = "dem") -> None:
        self.name = name

    def __call__(self, region: GeoRegion) -> xr.Dataset:
        return build_raster()[["red"]].rename(red="height").chunk()


class TopClass(ModelHubMixin):
    """A framework-free stand-in model: the class every chip scores highest.

    The Hub mixin writes `class_index` to `config.json` and reads it back.
    """

    def __init__(self, class_index: int = 1) -> None:
        self.class_index = class_index

    def _save_pretrained(self, save_directory: Path) -> None:
        pass

    @classmethod
    def _from_pretrained(
        cls,
        *,
        model_id,
        revision,
        cache_dir,
        force_download,
        local_files_only,
        token,
        **model_kwargs,
    ) -> "TopClass":
        return cls(**model_kwargs)


class Constant(Predictor[PredictedRaster]):
    """A framework-free stand-in predictor: every pixel is its model's class."""

    def __init__(self, model: TopClass, *, name: str = "class_id") -> None:
        self.model = model
        self.name = name

    def __call__(self, temporal_samples: TemporalSamples) -> PredictedRaster:
        predictions = []
        timespans = []
        for sample in temporal_samples:
            grid = sample.gs.geobox

            class_map = xr_zeros(grid, dtype="uint8") + self.model.class_index
            predictions.append(class_map.to_dataset(name=self.name))
            timespans.append(sample.gs.timespan)

        return stack_samples(predictions, timespans)


def create_pipeline(
    *ingestors: RasterIngestor,
    staging_folder: Path | None = None,
    **preprocessing,
) -> Pipeline:
    return Pipeline(
        list(ingestors),
        Preprocessor([], **preprocessing),
        Constant(TopClass()),
        CogPublisher(),
        staging_folder=staging_folder,
    )


def predict(pipeline: Pipeline) -> xr.Dataset:
    return pipeline(pipeline.ingest(REGION))


def test_every_collection_is_one_leaf_of_the_root(tmp_path):
    pipeline = create_pipeline(create_region_ingestor(tmp_path), Elevation())

    raster_tree = pipeline.ingest(REGION)

    assert list(raster_tree.children) == ["s2", "dem"]
    assert list(raster_tree["s2"].data_vars) == ["B04", "B03", "B02", "SCL"]
    assert not raster_tree["s2"].children


def test_two_collections_under_one_name_are_refused():
    pipeline = create_pipeline(Elevation(), Elevation())

    with pytest.raises(ValueError, match="'dem'"):
        pipeline.ingest(REGION)


def test_without_a_staging_folder_the_tree_is_loaded_into_memory(tmp_path):
    raster_tree = create_pipeline(create_region_ingestor(tmp_path)).ingest(REGION)

    assert isinstance(raster_tree["s2"].to_dataset().B04.data, np.ndarray)


def test_a_staged_tree_reads_only_its_staging_folder(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    expected = create_pipeline(create_region_ingestor(source)).ingest(REGION)
    pipeline = create_pipeline(
        create_region_ingestor(source), staging_folder=tmp_path / "run"
    )

    staged = pipeline.ingest(REGION)
    # The staged tree must not depend on the acquisitions' files any more.
    for path in source.iterdir():
        path.unlink()

    image = staged["s2"].to_dataset()
    xr.testing.assert_identical(image.compute(), expected["s2"].to_dataset())
    assert isinstance(image.B04.data, dask.array.Array)
    assert image.B04.chunks == ((1, 1), (2, 2), (2, 2))
    assert image.B04.gs.packing.add_offset == -0.1
    assert image.SCL.gs.flags.classes == SCL_CLASSES
    assert [path.name for path in (tmp_path / "run").iterdir()] == ["rasters.zarr"]


def test_a_staged_tree_is_not_overwritten(tmp_path):
    pipeline = create_pipeline(
        create_region_ingestor(tmp_path), staging_folder=tmp_path / "run"
    )
    pipeline.ingest(REGION)

    with pytest.raises(FileExistsError):
        pipeline.ingest(REGION)


def test_the_staged_tree_keeps_the_collection_time_chunks(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    pipeline = create_pipeline(
        create_region_ingestor(source, time_chunks=-1), staging_folder=tmp_path / "run"
    )

    staged = pipeline.ingest(REGION)

    assert staged["s2"].to_dataset().B04.chunks == ((2,), (2, 2), (2, 2))


class Footprints(Publisher[PredictedGeometries]):
    """A stand-in vector publisher."""

    def __call__(self, prediction, destination):
        return []


def test_a_publisher_of_another_representation_is_refused():
    with pytest.raises(TypeError, match="Constant makes"):
        Pipeline([Elevation()], Preprocessor([]), Constant(TopClass()), Footprints())


def test_the_prediction_stacks_every_temporal_sample_along_time(tmp_path):
    pipeline = create_pipeline(create_region_ingestor(tmp_path), time_freq="MS")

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
    expected = predict(create_pipeline(create_region_ingestor(source), time_freq="MS"))
    pipeline = create_pipeline(
        create_region_ingestor(source),
        staging_folder=tmp_path / "ingest",
        time_freq="MS",
    )

    prediction = predict(pipeline)

    xr.testing.assert_identical(prediction.compute(), expected)
    assert [path.name for path in (tmp_path / "ingest").iterdir()] == ["rasters.zarr"]


def test_a_pipeline_without_temporal_samples_keeps_a_timeless_prediction():
    pipeline = create_pipeline(Elevation())

    prediction = predict(pipeline)

    assert prediction.class_id.dims == ("y", "x")
    assert prediction.gs.geobox == build_raster().gs.geobox


def test_samples_without_a_time_axis_are_still_dated(tmp_path):
    pipeline = create_pipeline(
        create_region_ingestor(tmp_path), time_freq="D", time_axis=False
    )

    prediction = predict(pipeline)

    assert prediction.class_id.dims == ("time", "y", "x")
    assert prediction.time.dt.strftime("%Y-%m-%d").values.tolist() == [
        "2024-12-31",
        "2025-01-01",
    ]


def test_a_region_without_a_complete_temporal_sample_is_refused(tmp_path):
    pipeline = create_pipeline(
        create_region_ingestor(tmp_path), time_freq="MS", time_window=3
    )

    with pytest.raises(ValueError, match="no complete temporal window"):
        predict(pipeline)


CONFIG = {
    "ingestors": [
        {
            "class_path": "geosave.ml.Sentinel2L2AIngestor",
            "init_args": {"name": "image", "bands": ["B04", "B08"]},
        }
    ],
    "preprocessor": {
        "steps": [{"class_path": "geosave.ml.MaskAndScale"}],
        "time_freq": "MS",
    },
    "predictor": {
        "class_path": "tests.ml.pipeline.test_pipeline.Constant",
        "init_args": {"name": "classes"},
    },
    "publisher": {"class_path": "geosave.ml.CogPublisher"},
}


def test_from_config_builds_the_same_pipeline_from_a_mapping_or_a_file(tmp_path):
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump(CONFIG))

    for config in (CONFIG, path):
        pipeline = Pipeline.from_config(config, TopClass())
        assert [ingestor.bands for ingestor in pipeline.ingestors] == [["B04", "B08"]]
        assert pipeline.preprocessor.time_freq == "MS"
        assert isinstance(pipeline.predictor, Constant)
        assert pipeline.predictor.name == "classes"


def test_from_config_refuses_a_stage_of_the_wrong_kind():
    config = dict(CONFIG, predictor=CONFIG["publisher"])

    with pytest.raises(Exception, match="predictor"):
        Pipeline.from_config(config, TopClass())


class Normalize(Step):
    """A step whose arguments a config holds only as lists."""

    def __init__(self, mean: list[float]) -> None:
        self.mean = mean

    def __call__(self, tree: xr.DataTree) -> xr.DataTree:
        return tree


def create_released_pipeline() -> Pipeline:
    return Pipeline(
        ingestors=[Sentinel2L2AIngestor("image", ["B04", "B08"], resolution=20.0)],
        preprocessor=Preprocessor(
            [MaskAndScale(), Composite("MS", "median"), Normalize([0.1, 0.2])],
            time_freq="MS",
        ),
        predictor=Constant(TopClass(0)),
        publisher=CogPublisher(),
    )


def test_a_pipeline_built_from_instances_rebuilds_from_its_config():
    pipeline = create_released_pipeline()

    config = pipeline.to_config()
    rebuilt = Pipeline.from_config(config, pipeline.predictor.model)

    assert rebuilt.to_config() == config
    steps = config["preprocessor"]["init_args"]["steps"]
    assert [step["class_path"] for step in steps] == [
        "geosave.ml.MaskAndScale",
        "geosave.ml.Composite",
        "tests.ml.pipeline.test_pipeline.Normalize",
    ]
    assert config["ingestors"][0]["class_path"] == "geosave.ml.Sentinel2L2AIngestor"
    assert config["ingestors"][0]["init_args"]["provider"] == "planetary_computer"
    assert "model" not in config["predictor"]["init_args"]


def test_the_config_reads_attributes_changed_after_construction():
    pipeline = create_released_pipeline()
    predictor = pipeline.predictor
    assert isinstance(predictor, Constant)
    predictor.name = "classes"

    config = pipeline.to_config()

    assert config["predictor"]["init_args"]["name"] == "classes"


def test_a_value_no_config_holds_is_refused():
    pipeline = create_released_pipeline()
    normalize = pipeline.preprocessor.steps[2]
    assert isinstance(normalize, Normalize)
    normalize.mean = np.array([0.1, 0.2])  # pyright: ignore[reportAttributeAccessIssue]

    with pytest.raises(AttributeError, match="ndarray"):
        pipeline.to_config()


def test_a_value_that_does_not_fit_its_type_hint_is_refused():
    pipeline = create_released_pipeline()
    normalize = pipeline.preprocessor.steps[2]
    assert isinstance(normalize, Normalize)
    normalize.mean = "0.1"  # pyright: ignore[reportAttributeAccessIssue]

    with pytest.raises(ArgumentError, match="mean"):
        pipeline.to_config()


def test_a_stage_defined_in_main_is_refused(monkeypatch):
    pipeline = create_released_pipeline()
    monkeypatch.setattr(Normalize, "__module__", "__main__")

    with pytest.raises(ValueError, match="__main__"):
        pipeline.to_config()


def test_staging_folders_are_written_to_the_config_as_text(tmp_path):
    pipeline = create_released_pipeline()
    pipeline.staging_folder = tmp_path / "ingest"

    config = pipeline.to_config()

    assert config["staging_folder"] == str(tmp_path / "ingest")
    assert Pipeline.from_config(config, TopClass()).to_config() == config


def test_a_released_pipeline_loads_back_with_its_model(tmp_path):
    pipeline = create_released_pipeline()

    pipeline.save_pretrained(tmp_path)
    loaded = Pipeline.from_pretrained(tmp_path)

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "README.md",
        "config.json",
        "pipeline.yaml",
    ]
    assert loaded.to_config() == pipeline.to_config()
    assert isinstance(loaded.predictor.model, TopClass)
    assert loaded.predictor.model.class_index == 0
