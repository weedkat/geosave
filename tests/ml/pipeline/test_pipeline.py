"""Raster pipelines acquire, prepare and score observations in order."""

from pathlib import Path

import dask.array
import numpy as np
import pytest
import xarray as xr
from odc.geo.xr import xr_zeros
from pydantic import ValidationError

import geosave as gs
from geosave.geodata.products.stac.sentinel.s2_l2a import SCL_CLASS_MAP
from geosave.geodata.raster.sampling.temporal import group_timespan
from geosave.geodata.raster.utils.rasters import get_shared_grid
from geosave.geodata.region.region import GeoRegion
from geosave.ml import (
    BasePipeline,
    MaskAndScale,
    RasterIngestor,
    RasterPreprocessor,
    SCLCloudMask,
    SelectBands,
    dispatch,
)
from geosave.ml.pipeline.prediction.segmentation import SegmentationOutput
from geosave.ml.pipeline.preprocessing.raster.base import RasterStep
from geosave.ml.torch import SegmentationInput, SegmentationPipeline
from geosave.typing import NamedRasters
from tests.geodata.conftest import build_raster
from tests.geodata.products.stac.sentinel.test_s2_l2a import (
    REGION,
    create_region_product,
)


class Elevation(gs.products.RasterProduct):
    """A static collection with a single timeless raster on its own grid."""

    def load(self, region: GeoRegion, *, geobox=None) -> xr.Dataset:
        return build_raster()[["red"]].rename(red="height")[self.bands].chunk()


class Constant(SegmentationPipeline):
    """Exercise real segmentation preparation with a fixed class for every pixel."""

    def __init__(
        self,
        *,
        ingestor: RasterIngestor | None = None,
        preprocessor: RasterPreprocessor | None = None,
        name: str = "class_id",
        freq: str = "D",
        size: int = 1,
    ) -> None:
        self.ingestor = ingestor
        self.preprocessor = (
            preprocessor if preprocessor is not None else RasterPreprocessor()
        )
        self.name = name
        self.freq = freq
        self.size = size

    @dispatch
    def __call__(
        self, data: SegmentationInput, *, staging_folder: Path | None = None
    ) -> SegmentationOutput:
        prepared = self.prepare(data, staging_folder=staging_folder)
        groups = list(gs.iter_temporal(prepared, self.freq, size=self.size))
        if not groups:
            raise ValueError("no complete temporal group")

        predictions: list[xr.DataArray] = []
        timespans = []
        for group in groups:
            class_ids = xr_zeros(get_shared_grid(group), dtype="float32") + 1
            predictions.append(class_ids.rename(self.name))
            timespans.append(group_timespan(group))

        prediction = gs.stack_temporal(predictions, timespans)

        logits = xr.concat([1 - prediction, prediction], dim="band")
        return SegmentationOutput(
            logits=logits, class_map={0: "land", 1: "water"}, nodata=255
        )


class Record(RasterStep):
    """A step that records the mapping it received."""

    in_keys = []
    out_keys = []

    def __call__(self, data: NamedRasters) -> NamedRasters:
        self.received = data
        return data


class EmptyPrediction(Constant):
    """Keep ingestion tests independent of model computation."""

    @dispatch
    def __call__(
        self, data: SegmentationInput, *, staging_folder: Path | None = None
    ) -> SegmentationOutput:
        self.prepare(data, staging_folder=staging_folder)
        return SegmentationOutput(
            logits=xr.DataArray([0.0], dims="band"), class_map={0: "land"}, nodata=255
        )


def ingest(
    ingestor: RasterIngestor, *, staging_folder: Path | None = None
) -> NamedRasters:
    """Return the mapping the preprocessor receives from ingestion over REGION."""
    record = Record()
    pipeline = EmptyPrediction(
        preprocessor=RasterPreprocessor([record]),
        ingestor=ingestor,
    )

    pipeline(region=REGION, staging_folder=staging_folder)

    return record.received


def predict(pipeline: BasePipeline, staging_folder: Path | None = None) -> xr.DataArray:
    output = pipeline(region=REGION, staging_folder=staging_folder)
    assert isinstance(output, SegmentationOutput)
    return output.class_ids


def test_every_collection_is_one_named_dataset(tmp_path):
    rasters = ingest(
        RasterIngestor(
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
    rasters = ingest(RasterIngestor({"s2": create_region_product(tmp_path)}))

    assert isinstance(rasters["s2"].B04.data, np.ndarray)


def test_a_staged_tree_reads_only_its_staging_folder(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    expected = ingest(RasterIngestor({"s2": create_region_product(source)}))

    staged = ingest(
        RasterIngestor({"s2": create_region_product(source)}),
        staging_folder=tmp_path / "run",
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
    pipeline = Constant(
        ingestor=RasterIngestor({"s2": create_region_product(tmp_path)})
    )
    predict(pipeline, staging_folder=tmp_path / "run")

    with pytest.raises(FileExistsError):
        predict(pipeline, staging_folder=tmp_path / "run")


def test_the_staged_tree_keeps_the_collection_time_chunks(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    staged = ingest(
        RasterIngestor(
            {"s2": create_region_product(source, chunks={"time": -1, "x": 2, "y": 2})}
        ),
        staging_folder=tmp_path / "run",
    )

    assert staged["s2"].B04.chunks == ((2,), (2, 2), (2, 2))


def test_the_prediction_stacks_every_temporal_group_along_time(tmp_path):
    pipeline = Constant(
        ingestor=RasterIngestor({"s2": create_region_product(tmp_path)}), freq="MS"
    )

    prediction = predict(pipeline)

    assert prediction.dims == ("time", "y", "x")
    assert (prediction.values == 1).all()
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
        Constant(
            ingestor=RasterIngestor({"s2": create_region_product(source)}), freq="MS"
        )
    )
    pipeline = Constant(
        ingestor=RasterIngestor({"s2": create_region_product(source)}), freq="MS"
    )

    prediction = predict(pipeline, staging_folder=tmp_path / "ingest")

    xr.testing.assert_identical(prediction.compute(), expected)
    assert [path.name for path in (tmp_path / "ingest").iterdir()] == ["rasters.zarr"]


def test_a_pipeline_without_temporal_groups_keeps_a_timeless_prediction():
    pipeline = Constant(ingestor=RasterIngestor({"dem": Elevation(bands=["height"])}))

    prediction = predict(pipeline)

    assert prediction.dims == ("y", "x")
    assert prediction.gs.geobox == build_raster().gs.geobox


def test_a_region_without_a_complete_temporal_group_is_refused(tmp_path):
    pipeline = Constant(
        ingestor=RasterIngestor({"s2": create_region_product(tmp_path)}),
        freq="MS",
        size=3,
    )

    with pytest.raises(ValueError, match="no complete temporal group"):
        predict(pipeline)


def test_without_ingestion_the_preprocessor_receives_the_supplied_mapping():
    record = Record()
    pipeline = Constant(preprocessor=RasterPreprocessor([record]))
    scene = build_raster()
    rasters = {"image": scene, "extra": scene}

    pipeline(rasters=rasters)

    assert record.received is rasters


def test_a_supplied_dataset_satisfies_its_ingestor_in_band_order():
    s2 = gs.products.Sentinel2L2A(bands=["B04", "B08"])
    record = Record()
    pipeline = Constant(
        preprocessor=RasterPreprocessor(
            [SelectBands(bands=s2.bands, targets=["image"]), record]
        ),
        ingestor=RasterIngestor({"image": s2}),
    )
    scene = build_raster().rename(red="B08", nir="B04")
    rasters = {"image": scene.assign(B02=scene.B04), "extra": scene}

    pipeline(rasters=rasters)

    assert list(record.received["image"].data_vars) == ["B04", "B08"]
    with pytest.raises(KeyError, match="B08"):
        pipeline(rasters={"image": scene[["B04"]]})


def test_missing_product_requires_a_region():
    ingestor = RasterIngestor({"dem": Elevation(bands=["height"])})

    with pytest.raises(KeyError, match="region"):
        ingestor()


def test_regional_output_publishes_a_catalog(tmp_path):
    pipeline = Constant(
        ingestor=RasterIngestor({"s2": create_region_product(tmp_path)}), freq="MS"
    )

    output = pipeline(region=REGION)
    output.publish(tmp_path / "maps")
    catalog = gs.open_vector(tmp_path / "maps/catalog.parquet")

    assert isinstance(output, SegmentationOutput)
    assert output.class_ids.sizes["time"] == 2

    assert catalog.id.tolist() == ["20241231", "20250101"]


def test_raster_prediction_skips_ingestion_even_with_missing_products():
    pipeline = Constant(ingestor=RasterIngestor({"dem": Elevation(bands=["height"])}))
    output = pipeline(rasters={"image": build_raster()})
    assert isinstance(output, SegmentationOutput)
    assert output.class_ids.name == "class_id"


def test_region_uses_supplied_product_and_fetches_only_missing_inputs(tmp_path):
    scene = build_raster().chunk()
    record = Record()
    pipeline = Constant(
        ingestor=RasterIngestor(
            {
                "image": gs.products.Sentinel2L2A(bands=["B04"]),
                "dem": Elevation(bands=["height"]),
            }
        ),
        preprocessor=RasterPreprocessor([record]),
    )
    with pytest.raises(ValidationError, match="exactly one"):
        pipeline(region=REGION, rasters={"image": scene})
    with pytest.raises(ValidationError, match="exactly one"):
        pipeline()
    assert not list(tmp_path.iterdir())

    assert pipeline.ingestor is not None
    observations = pipeline.ingestor(REGION, rasters={"image": scene})
    data = SegmentationInput(rasters=observations.materialize(tmp_path))
    pipeline(data)
    assert record.received["image"] is scene
    assert list(gs.open_raster_tree(tmp_path / "rasters.zarr").children) == ["dem"]


def test_region_requires_an_ingestor():
    pipeline = Constant()
    with pytest.raises(ValueError, match="ingestor"):
        pipeline(region=REGION)


def test_hybrid_ingestion_keeps_the_supplied_auxiliary_array_lazy():
    auxiliary = build_raster().red.chunk()
    record = Record()
    pipeline = EmptyPrediction(
        ingestor=RasterIngestor({"dem": Elevation(bands=["height"])}),
        preprocessor=RasterPreprocessor([record]),
    )

    assert pipeline.ingestor is not None
    observations = pipeline.ingestor(REGION, rasters={"aux": auxiliary})
    pipeline(rasters=observations.materialize())

    assert record.received["aux"] is auxiliary
    assert isinstance(record.received["dem"].height.data, np.ndarray)


def test_staging_saves_raw_measurements_before_decoding_and_masking(tmp_path):
    record = Record()
    pipeline = EmptyPrediction(
        ingestor=RasterIngestor(
            {"s2": create_region_product(tmp_path, bands=["B04", "SCL"])}
        ),
        preprocessor=RasterPreprocessor(
            [
                SCLCloudMask(source="s2", output="clouds"),
                SelectBands(["B04"], targets=["s2"]),
                MaskAndScale(targets=["s2"]),
                record,
            ]
        ),
    )
    pipeline(region=REGION, staging_folder=tmp_path / "run")
    staged = gs.open_raster_tree(tmp_path / "run" / "rasters.zarr")
    assert list(staged.children) == ["s2"]
    raw = staged.children["s2"].to_dataset(inherit=False)
    assert raw.B04.dtype == np.uint16
    assert raw.B04.gs.packing.add_offset == -0.1
    assert raw.SCL.gs.flags.class_map == SCL_CLASS_MAP
    np.testing.assert_array_equal(raw.B04, 2000)
    np.testing.assert_allclose(record.received["s2"].B04, 0.1)
    assert record.received["clouds"].dtype == bool
    assert list(record.received["s2"].data_vars) == ["B04"]


@pytest.mark.parametrize("array", [False, True])
def test_bare_raster_is_always_image(array):
    scene = build_raster().chunk()
    raster = scene.red if array else scene
    record = Record()
    pipeline = Constant(preprocessor=RasterPreprocessor([record]))

    pipeline(rasters=raster)

    assert list(record.received) == ["image"]
    assert record.received["image"] is raster


def test_a_single_custom_source_still_needs_its_key():
    scene = build_raster()
    recipe = RasterPreprocessor([SelectBands(["red"], targets=["s2"], output="image")])
    pipeline = Constant(preprocessor=recipe)

    assert list(pipeline.raster_sources) == ["s2"]
    assert tuple(pipeline.raster_sources["s2"]) == ("red",)
    with pytest.raises(ValueError, match="image.*s2"):
        pipeline(rasters=scene)
    assert isinstance(pipeline(rasters={"s2": scene}), SegmentationOutput)


def test_inputs_describe_bands_and_separate_quality_fallback_without_fetching():
    product = gs.products.Sentinel2L2A(bands=["B04", "SCL"])
    pipeline = Constant(
        ingestor=RasterIngestor({"image": product}),
        preprocessor=RasterPreprocessor(
            [
                SCLCloudMask(output="clouds", scl_source="qa"),
                SelectBands(["B04"]),
            ]
        ),
    )

    assert list(pipeline.raster_sources) == ["image"]
    source = pipeline.raster_sources["image"]
    assert tuple(source) == ("SCL", "B04")
    assert source == {"SCL": "qa", "B04": None}
    assert pipeline.ingestor is not None
    assert pipeline.ingestor.products["image"] is product


def test_segmentation_requires_logits():
    with pytest.raises(ValueError, match="logits"):
        SegmentationOutput(logits=None, class_map={0: "land"}, nodata=255)  # type: ignore[arg-type]
