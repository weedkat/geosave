"""Raster pipelines acquire, prepare and score observations in order."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import dask.array
import dask.config
import numpy as np
import pytest
import torch
import xarray as xr
from pydantic import ValidationError

import geosave as gs
from geosave.geodata.raster.products.sentinel.s2_l2a import SCL_CLASS_MAP
from geosave.geodata.region.region import GeoRegion
from geosave.ml import (
    BasePipeline,
    MaskAndScale,
    RasterStep,
    SCLCloudMask,
    SelectBand,
    SelectBands,
    preprocess_rasters,
)
from geosave.ml.torch import (
    Module,
    SegmentationInput,
    SegmentationOutput,
    SegmentationPipeline,
)
from geosave.typing import NamedRasters
from tests.geodata.conftest import _refuse, build_raster
from tests.geodata.products.sentinel.test_s2_l2a import (
    REGION,
    create_region_product,
)


class Elevation:
    """A static collection with a single timeless raster on its own grid."""

    def load(self, region: GeoRegion, *, geobox=None) -> xr.Dataset:
        return build_raster()[["red"]].rename(red="height").chunk()


class WaterLogits(torch.nn.Module):
    """Give water a higher score at every pixel."""

    def forward(self, image):
        shape = (image.shape[0], *image.shape[-2:])
        return torch.stack((image.new_zeros(shape), image.new_ones(shape)), dim=1)


def regional_pipeline(
    product: gs.products.RasterProduct, *, temporal_size: int = 1
) -> SegmentationPipeline:
    return SegmentationPipeline(
        Module(WaterLogits(), in_keys=["image"], out_keys=["logits"]),
        products={"image": product},
        preprocessing=[MaskAndScale()],
        temporal_freq="MS",
        temporal_size=temporal_size,
        class_map={0: "land", 1: "water"},
        chip_size=2,
        nodata=255,
    )


class Record(RasterStep):
    """A step that records the mapping it received."""

    def __call__(self, data: NamedRasters) -> NamedRasters:
        self.received = data
        return data


class EmptyPrediction(SegmentationPipeline):
    """Keep ingestion tests independent of model computation."""

    def __init__(
        self,
        *,
        products: dict[str, gs.products.RasterProduct] | None = None,
        preprocessing: Sequence[RasterStep] | None = None,
    ) -> None:
        super().__init__(
            Module(torch.nn.Identity(), in_keys=["image"], out_keys=["logits"]),
            products=products,
            preprocessing=preprocessing,
            class_map={0: "land"},
            chip_size=2,
            nodata=255,
        )

    def predict(self, rasters: NamedRasters, **settings: Any) -> SegmentationOutput:
        return SegmentationOutput(
            logits=xr.DataArray([0.0], dims="band"), class_map={0: "land"}, nodata=255
        )


def predict(pipeline: BasePipeline, staging_folder: Path | None = None) -> xr.DataArray:
    output = pipeline(region=REGION, staging_folder=staging_folder)
    assert isinstance(output, SegmentationOutput)
    return output.class_ids


def test_every_collection_is_one_named_dataset(tmp_path):
    rasters = EmptyPrediction(
        products={
            "s2": create_region_product(tmp_path),
            "dem": Elevation(),
        }
    ).ingest(data=SegmentationInput(region=REGION))

    assert list(rasters) == ["s2", "dem"]
    assert list(rasters["s2"].data_vars) == ["B04", "B03", "B02", "SCL"]
    assert isinstance(rasters["s2"], xr.Dataset)


def test_cloud_masks_cannot_overwrite_an_input():
    scene = build_raster()
    with pytest.raises(ValueError, match="'dem'"):
        SCLCloudMask(source="s2", output="dem")({"s2": scene, "dem": scene})


def test_without_a_staging_folder_product_rasters_are_loaded_into_memory(tmp_path):
    rasters = EmptyPrediction(products={"s2": create_region_product(tmp_path)}).ingest(
        data=SegmentationInput(region=REGION)
    )

    assert isinstance(rasters["s2"].B04.data, np.ndarray)


def test_a_staged_tree_reads_only_its_staging_folder(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    pipeline = EmptyPrediction(products={"s2": create_region_product(source)})
    expected = pipeline.ingest(data=SegmentationInput(region=REGION))

    staged = pipeline.ingest(
        data=SegmentationInput(region=REGION),
        staging_folder=tmp_path / "run",
    )
    # The staged tree must not depend on the acquisitions' files any more.
    for path in source.iterdir():
        path.unlink()

    image = staged["s2"]
    xr.testing.assert_identical(image.compute(), expected["s2"])
    assert isinstance(image.B04.data, dask.array.Array)
    assert image.B04.chunks == ((1, 1), (2, 2), (2, 2))
    assert image.B04.attrs["add_offset"] == -0.1
    assert image.SCL.gs.class_map == SCL_CLASS_MAP
    assert [path.name for path in (tmp_path / "run").iterdir()] == ["rasters.zarr"]


def test_a_staged_tree_is_not_overwritten(tmp_path):
    pipeline = EmptyPrediction(products={"s2": create_region_product(tmp_path)})
    predict(pipeline, staging_folder=tmp_path / "run")

    with pytest.raises(FileExistsError):
        predict(pipeline, staging_folder=tmp_path / "run")


def test_the_staged_tree_keeps_the_collection_time_chunks(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    product = create_region_product(source, chunks={"time": -1, "x": 2, "y": 2})
    pipeline = EmptyPrediction(products={"s2": product})
    staged = pipeline.ingest(
        data=SegmentationInput(region=REGION), staging_folder=tmp_path / "run"
    )

    assert staged["s2"].B04.chunks == ((2,), (2, 2), (2, 2))


def test_the_prediction_stacks_every_temporal_group_along_time(tmp_path):
    pipeline = regional_pipeline(create_region_product(tmp_path, bands=["B04"]))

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
    expected = predict(regional_pipeline(create_region_product(source, bands=["B04"])))
    pipeline = regional_pipeline(create_region_product(source, bands=["B04"]))

    prediction = predict(pipeline, staging_folder=tmp_path / "ingest")

    xr.testing.assert_identical(prediction.compute(), expected)
    assert {path.name for path in (tmp_path / "ingest").iterdir()} == {
        "rasters.zarr",
        "logits",
    }


def test_a_pipeline_without_temporal_groups_keeps_a_timeless_prediction():
    pipeline = regional_pipeline(Elevation())

    prediction = predict(pipeline)

    assert prediction.dims == ("y", "x")
    assert prediction.gs.geobox == build_raster().gs.geobox


def test_a_region_without_a_complete_temporal_group_is_refused(tmp_path):
    pipeline = regional_pipeline(
        create_region_product(tmp_path, bands=["B04"]), temporal_size=3
    )

    pipeline.model.train()
    with pytest.raises(ValueError, match="no complete temporal group"):
        predict(pipeline)
    assert pipeline.model.training


def test_preprocessing_receives_the_supplied_mapping():
    record = Record()
    pipeline = EmptyPrediction(preprocessing=[record])
    scene = build_raster()
    rasters = {"image": scene, "extra": scene}

    pipeline(rasters=rasters)

    assert record.received is rasters


def test_a_supplied_dataset_uses_the_configured_bands_in_order():
    s2 = gs.products.Sentinel2L2A(bands=["B04", "B08"])
    record = Record()
    pipeline = EmptyPrediction(
        preprocessing=[SelectBands(bands=s2.bands, targets=["image"]), record],
        products={"image": s2},
    )
    scene = build_raster().rename(red="B08", nir="B04")
    rasters = {"image": scene.assign(B02=scene.B04), "extra": scene}

    pipeline(rasters=rasters)

    assert list(record.received["image"].data_vars) == ["B04", "B08"]
    with pytest.raises(KeyError, match="B08"):
        pipeline(rasters={"image": scene[["B04"]]})


def test_ingesting_without_products_fails():
    with pytest.raises(ValueError, match="products"):
        EmptyPrediction().ingest(data=SegmentationInput(region=REGION))


def test_each_regional_prediction_can_be_written_as_a_cog(tmp_path):
    pipeline = regional_pipeline(create_region_product(tmp_path, bands=["B04"]))

    output = pipeline(region=REGION)
    assert isinstance(output, SegmentationOutput)
    assert output.class_ids.sizes["time"] == 2

    for index in range(2):
        classes = output.class_ids.isel(time=index)
        path = classes.gs.to_cog(tmp_path / f"map-{index}.tif")
        with gs.open_raster(path) as saved:
            np.testing.assert_array_equal(saved.class_id, classes)


def test_supplied_rasters_skip_product_acquisition(monkeypatch):
    product = Elevation()
    monkeypatch.setattr(product, "load", _refuse)
    pipeline = EmptyPrediction(products={"dem": product})
    output = pipeline(rasters={"dem": build_raster().rename(red="height")})
    assert isinstance(output, SegmentationOutput)
    assert output.class_ids.name == "class_id"


def test_combine_a_local_image_with_an_independently_loaded_product():
    scene = build_raster().chunk()
    record = Record()
    pipeline = EmptyPrediction(
        products={
            "image": gs.products.Sentinel2L2A(bands=["B04"]),
            "dem": Elevation(),
        },
        preprocessing=[record],
    )
    with pytest.raises(ValidationError, match="exactly one"):
        pipeline(region=REGION, rasters={"image": scene})
    with pytest.raises(ValidationError, match="exactly one"):
        pipeline()

    with pytest.raises(ValueError, match="named rasters"):
        pipeline(rasters=scene)
    with pytest.raises(KeyError, match="dem"):
        pipeline(rasters={"image": scene})

    elevation = pipeline.products["dem"].load(REGION)
    pipeline(rasters={"image": scene, "dem": elevation})

    assert record.received["image"] is scene
    assert record.received["dem"] is elevation
    assert elevation.height.chunks is not None


def test_bbox_keywords_and_a_region_acquire_the_same_observations(tmp_path):
    pipeline = regional_pipeline(create_region_product(tmp_path, bands=["B04"]))
    expected = predict(pipeline)

    output = pipeline(bbox=REGION.extent.boundingbox, timespan="2024-12-31/2025-01-01")

    xr.testing.assert_identical(output.class_ids, expected)


def test_region_requires_products(monkeypatch):
    def unexpected_lookup(query):
        pytest.fail("A local pipeline should reject a place before geocoding.")

    monkeypatch.setattr(
        "geosave.ml.torch.pipelines.segmentation.search_places", unexpected_lookup
    )
    pipeline = EmptyPrediction()
    with pytest.raises(ValueError, match="products"):
        pipeline(region=REGION)
    with pytest.raises(ValueError, match="products"):
        pipeline(place="Menteng")


def test_staging_saves_raw_measurements_before_decoding_and_masking(tmp_path):
    record = Record()
    pipeline = EmptyPrediction(
        products={"s2": create_region_product(tmp_path, bands=["B04", "SCL"])},
        preprocessing=[
            SelectBand(source="s2", band="SCL", output="classification"),
            SCLCloudMask(source="classification", output="clouds"),
            SelectBands(bands=["B04"], targets=["s2"]),
            MaskAndScale(targets=["s2"]),
            record,
        ],
    )
    pipeline(region=REGION, staging_folder=tmp_path / "run")
    staged = gs.open_raster_tree(tmp_path / "run" / "rasters.zarr")
    assert list(staged.children) == ["s2"]
    raw = staged.children["s2"].to_dataset(inherit=False)
    assert raw.B04.dtype == np.uint16
    assert raw.B04.attrs["add_offset"] == -0.1
    assert raw.SCL.gs.class_map == SCL_CLASS_MAP
    np.testing.assert_array_equal(raw.B04, 2000)
    np.testing.assert_allclose(record.received["s2"].B04, 0.1)
    assert record.received["clouds"].dtype == bool
    assert list(record.received["s2"].data_vars) == ["B04"]


@pytest.mark.parametrize("array", [False, True])
def test_bare_raster_uses_the_product_name_before_preprocessing(array):
    scene = build_raster().chunk()
    raster = scene.red if array else scene
    record = Record()
    pipeline = EmptyPrediction(
        products={"optical": gs.products.Sentinel2L2A(bands=["B04"])},
        preprocessing=[record],
    )

    pipeline(rasters=raster)

    assert list(record.received) == ["optical"]
    assert record.received["optical"] is raster


def test_a_single_custom_source_still_needs_its_key():
    scene = build_raster()
    recipe = [SelectBands(bands=["red"], targets=["s2"], output="image")]
    pipeline = EmptyPrediction(preprocessing=recipe)

    with pytest.raises(ValueError, match="named rasters"):
        pipeline(rasters=scene)
    assert isinstance(pipeline(rasters={"s2": scene}), SegmentationOutput)


def test_segmentation_requires_logits():
    with pytest.raises(ValueError, match="logits"):
        SegmentationOutput(logits=None, class_map={0: "land"}, nodata=255)  # type: ignore[arg-type]


def test_cloud_mask_preserves_the_measurements(tmp_path):
    product = create_region_product(tmp_path, bands=["B04", "SCL"])
    process = [
        SelectBand(source="s2", band="SCL", output="classification"),
        SCLCloudMask(source="classification", output="clouds"),
        SelectBands(bands=["B04"], targets=["s2"]),
        MaskAndScale(targets=["s2"]),
    ]
    with dask.config.set(scheduler=_refuse):
        supplied = product.load(REGION)
        regional = preprocess_rasters({"s2": supplied}, process)
        data = {"s2": supplied[["B04"]], "qa": supplied[["SCL"]]}
        local = preprocess_rasters(
            data,
            [
                SelectBand(source="qa", band="SCL", output="classification"),
                *process[1:],
            ],
        )

    assert list(supplied.data_vars) == ["B04", "SCL"]
    assert supplied.B04.dtype == np.uint16
    assert list(regional) == ["s2", "classification", "clouds"]
    assert list(regional["s2"].data_vars) == ["B04"]
    assert regional["clouds"].dtype == bool
    assert regional["clouds"].name == "clouds"
    assert regional["clouds"].gs.geobox == regional["s2"].gs.geobox
    np.testing.assert_allclose(regional["s2"].B04, 0.1)
    np.testing.assert_array_equal(
        regional["clouds"].isel(time=0),
        np.array([[False, True], [True, False]]).repeat(2, axis=0).repeat(2, axis=1),
    )
    for key in regional:
        xr.testing.assert_identical(regional[key], local[key])
