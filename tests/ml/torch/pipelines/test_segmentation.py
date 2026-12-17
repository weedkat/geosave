"""Merged segmentation logits, class IDs and probabilities."""

import numpy as np
import pandas as pd
import pytest
import rasterio
import torch
import xarray as xr
from rasterio.errors import NotGeoreferencedWarning
from tensordict import TensorDictBase
from tensordict.nn import dispatch
from torch import nn

import geosave as gs
from geosave.errors import RasterValidationError
from geosave.ml import (
    ClassMask,
    Composite,
    RasterIngestor,
    RasterPreprocessor,
    SCLCloudMask,
    SelectBands,
    Stack,
)
from geosave.ml.pipeline.prediction.segmentation import SegmentationOutput
from geosave.ml.torch import Model, Module, SegmentationPipeline
from tests.geodata.raster.sampling.conftest import build_scene
from tests.ml.torch.pipelines.conftest import RUN, open_prepared

BINARY_CLASSES = {0: "water", 1: "trees"}
CLASS_MAP = {0: "water", 1: "trees", 2: "crops"}


def test_logit_bands_must_have_consecutive_class_ids_distinct_from_nodata():
    with pytest.raises(ValueError, match="class_map"):
        SegmentationPipeline(build_model(2), class_map={}, chip_size=2, nodata=255)
    with pytest.raises(ValueError, match="consecutive"):
        SegmentationPipeline(
            build_model(2), class_map={1: "water", 2: "trees"}, chip_size=2, nodata=255
        )
    with pytest.raises(ValueError, match="nodata"):
        SegmentationPipeline(
            build_model(2), class_map=BINARY_CLASSES, chip_size=2, nodata=0
        )


def test_colours_must_name_classes_in_the_legend():
    with pytest.raises(ValueError, match="255.*color_map"):
        SegmentationPipeline(
            build_model(2),
            class_map=BINARY_CLASSES,
            chip_size=2,
            nodata=255,
            color_map={255: "#000000"},
        )


def build_model(classes: int) -> Model:
    return Model.from_config(
        {
            "modules": {
                "encoder": {
                    "class_path": "geosave.ml.torch.models.modules.SmallCNN",
                    "init_args": {"in_channels": 4, "input_size": 64},
                },
                "decoder": {"class_path": "geosave.ml.torch.models.modules.Unet"},
                "head": {
                    "class_path": "geosave.ml.torch.models.modules.DenseHead",
                    "init_args": {"out_channels": classes},
                },
            },
            "selected_out_keys": ["logits"],
        }
    )


def test_predicted_class_ids_cover_the_source_grid_and_carry_the_legend():
    prepared = open_prepared()
    pipeline = SegmentationPipeline(
        build_model(3),
        class_map=CLASS_MAP,
        chip_size=64,
        chip_overlap=16,
        merge_window="hann",
        nodata=255,
    )

    class_ids = pipeline.predict(
        prepared,
        **RUN,
    ).class_ids

    assert isinstance(class_ids, xr.DataArray)
    assert class_ids.name == "class_id"
    assert class_ids.dims == ("time", "y", "x")
    assert class_ids.gs.geobox == prepared["image"].gs.geobox
    assert class_ids.dtype == np.uint8
    assert class_ids.gs.nodata == 255
    assert class_ids.gs.flags.class_map == CLASS_MAP
    assert set(np.unique(class_ids.values)) <= {0, 1, 2, 255}


def test_a_picture_without_a_crs_is_predicted_and_written_but_not_published(
    tmp_path,
):
    pixels = np.random.default_rng(0).integers(0, 255, (4, 70, 90), dtype="uint8")
    with rasterio.open(
        tmp_path / "picture.png",
        "w",
        driver="PNG",
        width=90,
        height=70,
        count=4,
        dtype="uint8",
    ) as picture:
        picture.write(pixels)

    with pytest.warns(NotGeoreferencedWarning):
        image = gs.open_raster(tmp_path / "picture.png")

    # A date, so publication reaches the missing CRS.
    image = image.expand_dims(time=[np.datetime64("2025-06-01")])

    pipeline = SegmentationPipeline(
        build_model(3),
        class_map=CLASS_MAP,
        chip_size=64,
        chip_overlap=16,
        nodata=255,
        preprocessor=RasterPreprocessor(
            [Stack(output="image", inputs=["image"], dtype="float32")]
        ),
    )
    data = pipeline(rasters={"image": image}, **RUN)

    assert isinstance(data.class_ids, xr.DataArray)
    class_ids = data.class_ids
    assert class_ids.gs.crs is None
    assert class_ids.shape == (1, 70, 90)

    path = tmp_path / "classes.tif"
    class_ids.gs.to_cog(path)

    with gs.open_raster(path) as written:
        assert written.gs.geobox == image.gs.geobox

    with pytest.raises(RasterValidationError, match="assign_crs"):
        data.publish(tmp_path / "maps")


def create_logits(probabilities: list[list[float]]) -> xr.DataArray:
    """Logits whose softmax over `band` gives each pixel's probabilities, one pixel per row."""
    logits = np.log(np.array(probabilities, dtype="float32")).T
    return xr.DataArray(logits[:, np.newaxis, :], dims=("band", "y", "x"))


def test_thresholds_mask_only_class_ids_after_merging():
    pipeline = SegmentationPipeline(
        build_model(2), class_map=CLASS_MAP, chip_size=2, nodata=255
    )
    logits = create_logits(
        [[0.4, 0.3, 0.3], [0.25, 0.5, 0.25], [0.1, 0.2, 0.7], [np.nan] * 3]
    )

    output = pipeline.postprocess(logits.chunk({"x": 2}))

    assert output.confidence.chunks is not None
    assert output.class_ids.chunks is not None
    assert output.class_ids.values.tolist() == [[255, 1, 2, 255]]
    np.testing.assert_allclose(output.confidence, [[0.4, 0.5, 0.7, np.nan]], atol=1e-6)
    xr.testing.assert_identical(output.logits, logits.rename("logits"))


def test_scores_are_derived_from_logits_without_changing_them():
    logits = create_logits([[0.7, 0.2, 0.1], [0.1, 0.5, 0.4], [0.1, 0.8, 0.1]])
    logits[:, 0, 2] = np.nan
    original = logits.copy()
    output = SegmentationOutput(
        logits=logits, class_map=CLASS_MAP, nodata=255, color_map={0: "#0000FF"}
    )

    assert output.class_ids.values.tolist() == [[0, 1, 255]]
    assert output.class_ids.gs.color_map[0] == "#0000FF"
    np.testing.assert_allclose(output.confidence, [[0.7, 0.5, np.nan]], atol=1e-6)
    np.testing.assert_allclose(
        output.probabilities[:, 0, 1], [0.1, 0.5, 0.4], atol=1e-6
    )
    assert output.probabilities[:, 0, 2].isnull().all()
    xr.testing.assert_identical(output.logits, original)


def test_a_model_with_another_class_count_is_refused():
    with pytest.raises(ValueError, match="3 logit bands"):
        SegmentationOutput(
            logits=create_logits([[0.5, 0.3, 0.2]]), class_map={0: "water"}, nodata=255
        )


def test_logits_merged_in_a_staging_folder_equal_those_merged_in_memory(tmp_path):
    model = build_model(3)
    pipeline = SegmentationPipeline(
        model, class_map=CLASS_MAP, chip_size=64, chip_overlap=16, nodata=255
    )

    expected = pipeline.predict(
        open_prepared(),
        **RUN,
    ).logits
    prediction = pipeline.predict(
        open_prepared(),
        staging_folder=tmp_path,
        **RUN,
    ).logits

    assert prediction.chunks is not None
    xr.testing.assert_identical(prediction.compute(), expected)
    assert [path.name for path in (tmp_path / "logits").iterdir()] == ["0.zarr"]


class BandLogits(Module):
    """Record the model inputs and use the two bands as the class logits."""

    in_keys = ["image"]
    out_keys = ["logits"]

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))
        self.images: list[torch.Tensor] = []

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        image = tensordict[self.in_keys[0]]
        self.images.append(image.clone())
        if image.ndim == 5:
            image = image.mean(dim=1)
        tensordict[self.out_keys[0]] = self.scale * image
        return tensordict


def test_overlap_merges_logits_in_time_order_and_ignores_auxiliary_rasters():
    scene = build_scene(times=pd.to_datetime(["2025-01-01", "2025-01-02"]))
    image = scene.gs.to_array()
    data = RasterPreprocessor(outputs=["image"])(
        {"image": image, "clouds": scene.red >= 0}
    )
    head = BandLogits()
    pipeline = SegmentationPipeline(
        Model({"model": head}),
        class_map=BINARY_CLASSES,
        chip_size=6,
        chip_overlap=2,
        nodata=255,
    )
    output = pipeline.predict(
        data,
        device="cpu",
        batch_size=3,
    )

    assert [len(batch) for batch in head.images] == [3, 3, 2]
    assert output.logits.dims == ("time", "band", "y", "x")
    assert output.logits.gs.geobox == image.gs.geobox
    np.testing.assert_array_equal(output.logits.time, image.time)
    np.testing.assert_allclose(output.logits, image, rtol=3e-7)
    assert (output.class_ids == 1).all()


def test_segmentation_keeps_cloudy_observations_in_the_monthly_input(tmp_path):
    scene = build_scene(times=pd.to_datetime(["2025-01-02", "2025-01-20"]))
    # The last date is cloudy everywhere. Only the first column is cloudy
    # on both dates. A last-date mask would incorrectly suppress the whole map.
    scl = xr.where((scene.red >= 100) | (scene.x == scene.x[0]), 9, 4)
    data = {"s2": scene.assign(SCL=scl)}
    head = BandLogits()
    pipeline = SegmentationPipeline(
        Model({"model": head}),
        class_map={0: "water", 1: "trees"},
        chip_size=10,
        temporal_freq="MS",
        nodata=255,
        preprocessor=RasterPreprocessor(
            [
                SCLCloudMask(source="s2", output="clouds"),
                SelectBands(["red", "nir"], targets=["s2"]),
                Composite("MS", "mean", targets=["s2"], mask_sources={"clouds": "s2"}),
                Stack(inputs=["s2"], output="image"),
            ],
            outputs=["image"],
        ),
    )

    result = pipeline(
        rasters=data,
        staging_folder=tmp_path,
        **RUN,
    )

    assert result.class_ids.sizes["time"] == 1
    np.testing.assert_allclose(head.images[0][0, 0], scene.red.mean("time"))
    np.testing.assert_allclose(result.logits[0, 0], scene.red.mean("time"))


def test_sdk_product_excludes_clouds_before_predicting_interpolated_pixels():
    dates = pd.to_datetime(["2025-01-02", "2025-01-20", "2025-02-12", "2025-03-03"])
    scene = build_scene(times=dates)
    requested = scene.gs.region

    class SDKProduct(gs.products.RasterProduct):
        def load(self, region, *, geobox=None):
            assert region is requested
            assert self.bands == ["red", "nir", "QA"]
            cloudy = (scene.red >= 100) & (scene.red < 300)
            return scene.assign(QA=xr.where(cloudy, 32, 0))[self.bands]

    head = BandLogits()
    optical = SDKProduct(bands=["red", "nir", "QA"])
    monthly = Composite(
        "MS",
        "mean",
        targets=["optical"],
        mask_sources={"clouds": "optical"},
        exclude=["clouds"],
        interpolation="linear",
    )
    pipeline = SegmentationPipeline(
        Model({"model": head}),
        class_map={0: "water", 1: "trees"},
        chip_size=10,
        temporal_freq="MS",
        nodata=255,
        ingestor=RasterIngestor({"optical": optical}),
        preprocessor=RasterPreprocessor(
            [
                ClassMask(source="optical", output="clouds", band="QA", values=[32]),
                SelectBands(["red", "nir"], targets=["optical"]),
                monthly,
                Stack(inputs=["optical"], output="image"),
            ],
            outputs=["image"],
        ),
    )

    result = pipeline(region=requested, **RUN)

    # January has one clear observation. February gets a value from its
    # neighbors, but no clear observation to support a prediction.
    assert head.images[0].shape == (3, 2, 10, 10)
    np.testing.assert_allclose(head.images[0][:, 0, 0, 0], [0, 300 * 31 / 59, 300])
    np.testing.assert_allclose(result.logits[:, 0, 0, 0], [0, 300 * 31 / 59, 300])


def test_publish_confidence_only_preserves_scores_and_masks_uncertain_classes(tmp_path):
    pipeline = SegmentationPipeline(
        build_model(3),
        class_map=CLASS_MAP,
        chip_size=64,
        nodata=255,
        thresholds=1.0,
    )
    output = pipeline.predict(open_prepared(), **RUN)
    expected = output.probabilities.max("band", skipna=False)

    catalog = output.publish(tmp_path, confidence=True)
    assets = catalog.iloc[0].stac.to_item().assets
    assert set(assets) == {"class_id", "confidence"}
    with gs.open_raster(assets["confidence"].href) as raster:
        np.testing.assert_allclose(raster.confidence, expected[0], atol=1e-6)
    with gs.open_raster(assets["class_id"].href) as raster:
        np.testing.assert_array_equal(raster.class_id, output.class_ids[0])


def test_segmentation_publishes_one_probability_band_per_class(tmp_path):
    pipeline = SegmentationPipeline(
        build_model(3), class_map=CLASS_MAP, chip_size=64, nodata=255
    )
    output = pipeline.predict(
        open_prepared(),
        **RUN,
    )
    assert output.probabilities is not None and output.confidence is not None
    assert output.probabilities.dims == ("time", "band", "y", "x")

    assets = (
        output.publish(tmp_path, confidence=True, probabilities=True)
        .iloc[0]
        .stac.to_item()
        .assets
    )
    assert set(assets) == {"class_id", "confidence", "probabilities"}
    with gs.open_raster(assets["probabilities"].href) as bands:
        assert list(bands.data_vars) == [
            "probability_0",
            "probability_1",
            "probability_2",
        ]
        np.testing.assert_allclose(bands.to_array(), output.probabilities[0])
    with gs.open_raster(assets["confidence"].href) as raster:
        np.testing.assert_allclose(raster.confidence, output.confidence[0])


def test_calibrated_thresholds_survive_release(tmp_path):
    from geosave.ml import AutoPipeline, ThresholdCalibrator

    pipeline = SegmentationPipeline(
        build_model(3), class_map=CLASS_MAP, chip_size=64, nodata=255
    )
    assert pipeline.thresholds == dict.fromkeys(CLASS_MAP, 0.5)
    pipeline.thresholds = {0: 0.95}

    logits = create_logits([[0.9, 0.05, 0.05], [0.6, 0.2, 0.2], [0.1, 0.8, 0.1]])
    output = pipeline.postprocess(logits.chunk({"x": 2}).expand_dims(time=[0]))
    assert output.class_ids.values.tolist() == [[[255, 255, 1]]]

    calibrator = ThresholdCalibrator(steps=5)
    calibrator.update(output, xr.DataArray([[0, 1, 255]], dims=("y", "x")))
    assert calibrator.compute()[0] == 0.75
    calibrator.update(
        output, xr.DataArray([[0, 1, 1]], dims=("y", "x")).chunk({"x": 1})
    )
    np.testing.assert_allclose(calibrator.scores.sel(class_id=0), [0.5, 0.5, 0.5, 1, 0])
    np.testing.assert_allclose(
        calibrator.scores.sel(class_id=1), [1 / 3, 1 / 3, 1 / 3, 1 / 3, 0]
    )

    pipeline.thresholds = calibrator.compute()
    assert pipeline.thresholds == {0: 0.75, 1: 0.0, 2: 0.5}
    pipeline.save_pretrained(tmp_path)
    loaded = AutoPipeline.from_pretrained(tmp_path)
    assert isinstance(loaded, SegmentationPipeline)
    assert loaded.thresholds == pipeline.thresholds
    assert loaded.postprocess(logits).class_ids.values.tolist() == [[0, 255, 1]]

    calibrator.reset()
    with pytest.raises(ValueError, match="update"):
        calibrator.compute()


def test_thresholds_validate_class_ids_and_allow_disabling():
    pipeline = SegmentationPipeline(
        build_model(3), class_map=CLASS_MAP, chip_size=64, nodata=255
    )
    with pytest.raises(ValueError, match="unknown class"):
        pipeline.thresholds = {3: 0.5}
    with pytest.raises(ValueError, match="between"):
        pipeline.thresholds = {0: 1.1}

    pipeline.thresholds = None
    assert pipeline.postprocess(create_logits([[0.4, 0.3, 0.3]])).class_ids.item() == 0


def test_mask_union_follows_dates_and_excludes_pixels_from_calibration():
    from geosave.ml import ThresholdCalibrator

    scene = build_scene(times=pd.to_datetime(["2025-01-01", "2025-01-02"]))
    clouds = scene.red < 10
    snow = scene.red >= 190
    image = scene.gs.to_array()
    pipeline = SegmentationPipeline(
        Model({"model": BandLogits()}),
        class_map=BINARY_CLASSES,
        chip_size=6,
        chip_overlap=2,
        nodata=255,
        mask=["clouds", "snow"],
    )
    output = pipeline.predict({"image": image, "clouds": clouds, "snow": snow}, **RUN)

    invalid = clouds | snow
    assert output.logits.chunks is not None
    np.testing.assert_allclose(output.logits, image.where(~invalid), rtol=3e-7)
    np.testing.assert_array_equal(output.class_ids, xr.where(invalid, 255, 1))
    np.testing.assert_array_equal(output.confidence.isnull(), invalid)
    np.testing.assert_array_equal(output.probabilities.isnull().all("band"), invalid)

    calibrator = ThresholdCalibrator()
    calibrator.update(output, xr.ones_like(scene.red, dtype="int64"))
    assert calibrator.scores.sel(class_id=1, threshold=0).item() == 1


def test_only_available_masks_apply_and_model_inputs_remain_required():
    scene = build_scene(times=None)
    image = scene.gs.to_array()
    pipeline = SegmentationPipeline(
        Model({"model": BandLogits()}),
        class_map=BINARY_CLASSES,
        chip_size=10,
        nodata=255,
        mask=["clouds", "snow"],
    )

    unmasked = pipeline(rasters=image, **RUN)
    np.testing.assert_allclose(unmasked.logits, image)

    snow = scene.red < 10
    masked = pipeline(rasters={"image": image, "snow": snow}, **RUN)
    np.testing.assert_array_equal(masked.class_ids, xr.where(snow, 255, 1))

    with pytest.raises(KeyError, match="image"):
        pipeline(rasters={"snow": snow}, **RUN)


def test_prediction_mask_must_be_boolean_and_on_the_prediction_grid():
    scene = build_scene(times=None)
    pipeline = SegmentationPipeline(
        Model({"model": BandLogits()}),
        class_map=BINARY_CLASSES,
        chip_size=10,
        nodata=255,
        mask="clouds",
    )
    image = scene.gs.to_array()
    with pytest.raises(TypeError, match="boolean"):
        pipeline.predict({"image": image, "clouds": scene.red}, **RUN)
    with pytest.raises(ValueError, match="prediction grid"):
        pipeline.predict({"image": image, "clouds": scene.red[:, 1:] > 2}, **RUN)


def test_add_scl_mask_after_training_and_reload_the_pipeline(tmp_path):
    scene = build_scene(times=None)
    scl = scene.assign(SCL=xr.where(scene.red < 10, 9, 4))[["SCL"]]
    training = RasterPreprocessor(
        [
            SelectBands(["red", "nir"], targets=["image"]),
            Stack(inputs=["image"], output="image"),
        ]
    )
    pipeline = SegmentationPipeline(
        Model({"model": BandLogits()}),
        class_map=BINARY_CLASSES,
        chip_size=10,
        nodata=255,
        preprocessor=training,
    )

    pipeline.preprocessor = RasterPreprocessor(
        [SCLCloudMask(scl_source="scl", output="clouds"), *training.steps],
        outputs=["image", "clouds"],
    )
    pipeline.mask = "clouds"
    pipeline.thresholds = {1: 0.6}
    assert set(training({"image": scene})) == {"image"}

    rasters = {"image": scene, "scl": scl}
    before = pipeline(rasters=rasters, device="cpu")
    np.testing.assert_array_equal(before.class_ids, xr.where(scene.red < 10, 255, 1))

    pipeline.save_pretrained(tmp_path)
    loaded = SegmentationPipeline.from_pretrained(tmp_path)
    assert loaded.mask == "clouds"
    assert loaded.thresholds == pipeline.thresholds
    xr.testing.assert_identical(
        loaded(rasters=rasters, device="cpu").logits, before.logits
    )
