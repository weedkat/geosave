from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import pytest
import rasterio
import torch
import xarray as xr
from rasterio.errors import NotGeoreferencedWarning
from torch import nn

import geosave as gs
from geosave.errors import RasterValidationError
from geosave.geodata.raster.context.typing import Centroid
from geosave.geodata.raster.sampling.typing import Chipping, Sampling
from geosave.ml import (
    ClassMask,
    CogPublisher,
    Composite,
    Ingestor,
    Pipeline,
    Preprocessor,
    SCLCloudMask,
    SelectBands,
    Stack,
)
from geosave.ml.pipeline.typing import PipelineData
from geosave.ml.torch import ModelChain, RegressionPredictor, SegmentationPredictor
from geosave.ml.torch.typing import Image, ImageSeries
from tests.geodata.raster.sampling.conftest import build_scene

ASSETS = Path(__file__).parents[5] / "docs" / "assets"
CLASS_MAP = {0: "water", 1: "trees", 2: "crops"}
RUN = {"device": "cpu", "dtype": "float32", "batch_size": 8}


def open_prepared() -> dict[str, xr.DataArray]:
    image = gs.open_raster(ASSETS / "training-image.tif").gs.mask_and_scale()
    return {"image": image.gs.to_array()}


def build_model(classes: int) -> ModelChain:
    return ModelChain.from_config(
        {
            "encoder": {
                "name": "small_cnn",
                "init_args": {"in_channels": 4, "input_size": 64},
            },
            "decoder": {"name": "unet"},
            "head": {
                "name": "segmentation",
                "init_args": {"num_classes": classes},
            },
        }
    )


def test_predicted_class_ids_cover_the_sample_grid_and_carry_the_legend():
    prepared = open_prepared()
    predictor = SegmentationPredictor(
        CLASS_MAP, Chipping(64, overlap=16, window="hann"), Sampling(), nodata=255
    )

    prediction = predictor(
        PipelineData(prepared), build_model(3), staging_folder=None, **RUN
    ).prediction

    assert prediction is not None
    class_ids = prediction.class_id
    assert class_ids.dims == ("time", "y", "x")
    assert class_ids.gs.geobox == prepared["image"].gs.geobox
    assert class_ids.dtype == np.uint8
    assert class_ids.gs.nodata == 255
    assert class_ids.gs.flags.class_map == CLASS_MAP
    assert set(np.unique(class_ids.values)) <= {0, 1, 2}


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

    # A date, so the publisher reaches the missing place.
    image = image.expand_dims(time=[np.datetime64("2025-06-01")])

    pipeline = Pipeline(
        build_model(3),
        SegmentationPredictor(
            CLASS_MAP,
            Chipping(64, overlap=16),
            Sampling(),
            nodata=255,
        ),
        preprocessor=Preprocessor(
            [Stack(output="image", inputs=["image"], dtype="float32")]
        ),
    )
    data = pipeline(PipelineData({"image": image}), staging_folder=None, **RUN)

    assert isinstance(data.prediction, xr.Dataset)
    class_ids = data.prediction.class_id
    assert class_ids.gs.crs is None
    assert class_ids.shape == (1, 70, 90)

    path = tmp_path / "classes.tif"
    gs.io.write_cog(data.prediction, path)

    with gs.open_raster(path) as written:
        assert written.gs.geobox == image.gs.geobox

    with pytest.raises(RasterValidationError, match="assign_crs"):
        CogPublisher()(data, destination=tmp_path / "maps")


def create_logits(probabilities: list[list[float]]) -> xr.DataArray:
    """Logits whose softmax over `band` gives each pixel's probabilities, one pixel per row."""
    logits = np.log(np.array(probabilities, dtype="float32")).T
    return xr.DataArray(logits[:, np.newaxis, :], dims=("band", "y", "x"))


def test_a_class_below_its_threshold_and_an_unreached_pixel_are_nodata():
    logits = create_logits([[0.7, 0.2, 0.1], [0.1, 0.5, 0.4], [0.1, 0.8, 0.1]])
    logits[:, 0, 2] = np.nan
    predictor = SegmentationPredictor(
        CLASS_MAP, Chipping(64), Sampling(), nodata=255, thresholds={1: 0.6}
    )

    class_ids = predictor.postprocess(logits).class_id

    assert class_ids.values.tolist() == [[0, 255, 255]]


def test_a_model_with_another_class_count_is_refused():
    predictor = SegmentationPredictor(
        {0: "water"}, Chipping(64), Sampling(), nodata=255
    )

    with pytest.raises(ValueError, match="3 logit bands"):
        predictor.postprocess(create_logits([[0.5, 0.3, 0.2]]))


def test_regression_names_each_band_with_its_unit():
    estimates = xr.DataArray(np.ones((2, 1, 1), "float32"), dims=("band", "y", "x"))
    predictor = RegressionPredictor(
        ["biomass", "height"], Chipping(64), Sampling(), units=["t/ha", "m"]
    )

    quantities = predictor.postprocess(estimates=estimates)

    assert list(quantities.data_vars) == ["biomass", "height"]
    assert quantities.biomass.attrs["units"] == "t/ha"
    assert quantities.height.attrs["units"] == "m"


def test_regression_rejects_a_unit_string_that_would_split_across_variables():
    with pytest.raises(TypeError, match="units must be a list"):
        RegressionPredictor(["root_mass", "shoot_mass"], Chipping(64), units="kg")  # type: ignore[arg-type]


def test_regression_requires_distinct_output_names_and_a_unit_for_each_if_given():
    with pytest.raises(ValueError, match="distinct name"):
        RegressionPredictor(["height", "height"], Chipping(64))

    with pytest.raises(ValueError, match="one entry per variable"):
        RegressionPredictor(["height", "biomass"], Chipping(64), units=["m"])


class Located(nn.Module):
    """Use the chip's latitude as the estimate for each variable."""

    inputs = ("image", "centroid")
    outputs = ("estimates",)

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, image: Image, centroid: Centroid[torch.Tensor]) -> Image:
        latitude = centroid[:, 0].reshape(-1, 1, 1, 1)
        return (latitude * self.scale).expand(-1, 2, *image.shape[-2:]).clone()


def test_context_inputs_are_read_by_the_reader_of_their_type():
    predictor = RegressionPredictor(["a", "b"], Chipping(128), Sampling())

    quantities = predictor(
        PipelineData(open_prepared()),
        ModelChain(head=Located()),
        staging_folder=None,
        **RUN,
    ).prediction

    assert quantities is not None
    latitude = float(quantities.a.mean())
    assert 19 < latitude < 21


type Elevation[A] = Annotated[A, "elevation (batch)"]


class Elevated(nn.Module):
    """Use the chip's elevation as the estimate for each variable."""

    inputs = ("image", "elevation")
    outputs = ("estimates",)

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, image: Image, elevation: Elevation[torch.Tensor]) -> Image:
        height = elevation.reshape(-1, 1, 1, 1)
        return (height * self.scale).expand(-1, 2, *image.shape[-2:]).clone()


def test_an_input_of_an_unknown_context_type_is_a_pixel_input_to_supply():
    model = ModelChain(head=Elevated())
    predictor = RegressionPredictor(["a", "b"], Chipping(128), Sampling())

    assert model.pixel_inputs == ("image", "elevation")
    with pytest.raises(KeyError, match="'elevation'"):
        predictor(PipelineData(open_prepared()), model, staging_folder=None, **RUN)


def test_logits_merged_in_a_staging_folder_equal_those_merged_in_memory(tmp_path):
    model = build_model(3)
    predictor = SegmentationPredictor(
        CLASS_MAP, Chipping(64, overlap=16), Sampling(), nodata=255
    )

    expected = predictor(
        PipelineData(open_prepared()), model, staging_folder=None, **RUN
    ).prediction
    prediction = predictor(
        PipelineData(open_prepared()), model, staging_folder=tmp_path, **RUN
    ).prediction

    assert prediction is not None
    xr.testing.assert_identical(prediction.compute(), expected)
    assert [path.name for path in (tmp_path / "logits").iterdir()] == ["0.zarr"]


def test_staged_regression_preserves_estimates_and_units(tmp_path):
    predictor = RegressionPredictor(
        ["latitude", "copy"], Chipping(64, overlap=16), units=["degrees", "degrees"]
    )
    model = ModelChain(head=Located())
    data = PipelineData(open_prepared())

    expected = predictor(data, model, staging_folder=None, **RUN).prediction
    staged = predictor(data, model, staging_folder=tmp_path, **RUN).prediction

    assert staged is not None
    xr.testing.assert_identical(staged.compute(), expected)
    assert (tmp_path / "estimates" / "0.zarr").is_dir()


def test_auxiliary_rasters_do_not_choose_the_model_grid_or_date():
    prepared = open_prepared()
    aux = (
        prepared["image"]
        .isel(x=slice(0, 2), y=slice(0, 2))
        .assign_coords(time=np.datetime64("2011-06-13"))
    )
    model = ModelChain(head=Located())
    predictor = RegressionPredictor(["a", "b"], Chipping(128), Sampling())

    expected = predictor(PipelineData(prepared), model, staging_folder=None, **RUN)
    result = predictor(
        PipelineData({**prepared, "quality": aux}), model, staging_folder=None, **RUN
    )

    xr.testing.assert_identical(result.prediction, expected.prediction)


class BandLogits(nn.Module):
    """Record the model inputs and use the two bands as the class logits."""

    inputs = ("image",)
    outputs = ("logits",)

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))
        self.images: list[torch.Tensor] = []

    def forward(self, image: Image | ImageSeries) -> Image:
        self.images.append(image.clone())
        if image.ndim == 5:
            image = image.mean(dim=1)
        return self.scale * image


@pytest.mark.parametrize("dated", [False, True])
def test_cloud_mask_only_suppresses_predictions_cloudy_in_every_observation(dated):
    dates = pd.to_datetime(["2025-01-01", "2025-01-02"]) if dated else None
    scene = build_scene(times=dates)
    clouds = xr.zeros_like(scene.red, dtype=bool).compute()
    clouds[..., 2, 3] = True
    if dated:
        clouds[0, 0, 0] = True

    data = PipelineData({"image": scene.gs.to_array(), "clouds": clouds.chunk()})
    head = BandLogits()
    model = ModelChain(head=head)
    classes = {0: "water", 1: "trees"}
    sampling = Sampling("D", size=2) if dated else Sampling()
    unmasked = SegmentationPredictor(classes, Chipping(10), sampling, nodata=255)
    masked = SegmentationPredictor(
        classes, Chipping(10), sampling, nodata=255, invalid_mask="clouds"
    )

    baseline = unmasked(data, model, staging_folder=None, **RUN).prediction
    prediction = masked(data, model, staging_folder=None, **RUN).prediction

    assert baseline is not None and prediction is not None
    torch.testing.assert_close(head.images[0], head.images[1])
    assert list(prediction.data_vars) == ["class_id"]
    assert prediction.class_id.gs.nodata == 255
    assert (baseline.class_id == 1).all()
    expected = baseline.class_id.copy()
    expected[..., 2, 3] = 255
    xr.testing.assert_identical(prediction.class_id.compute(), expected)


def test_segmentation_keeps_cloudy_observations_in_the_monthly_input(tmp_path):
    scene = build_scene(times=pd.to_datetime(["2025-01-02", "2025-01-20"]))
    # The last date is cloudy everywhere. Only the first column is cloudy
    # on both dates. A last-date mask would incorrectly suppress the whole map.
    scl = xr.where((scene.red >= 100) | (scene.x == scene.x[0]), 9, 4)
    data = PipelineData({"s2": scene.assign(SCL=scl)})
    head = BandLogits()
    pipeline = Pipeline(
        ModelChain(head=head),
        SegmentationPredictor(
            {0: "water", 1: "trees"},
            Chipping(10),
            Sampling("MS"),
            nodata=255,
            invalid_mask="clouds",
        ),
        preprocessor=Preprocessor(
            [
                SCLCloudMask(source="s2", output="clouds"),
                SelectBands(["red", "nir"], targets=["s2"]),
                Composite("MS", "mean", targets=["s2"], mask_sources={"clouds": "s2"}),
                Stack(inputs=["s2"], output="image"),
            ]
        ),
    )

    result = pipeline(data, staging_folder=tmp_path, **RUN)

    assert result.prediction is not None
    assert result.prediction.sizes["time"] == 1
    np.testing.assert_allclose(head.images[0][0, 0], scene.red.mean("time"))
    ids = result.prediction.class_id.compute()
    assert (ids[..., 0] == 255).all()
    assert (ids[..., 1:] == 1).all()


def test_sdk_product_excludes_clouds_and_masks_interpolated_predictions():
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
    pipeline = Pipeline(
        ModelChain(head=head),
        SegmentationPredictor(
            {0: "water", 1: "trees"},
            Chipping(10),
            Sampling("MS"),
            nodata=255,
            invalid_mask="clouds",
        ),
        ingestor=Ingestor({"optical": optical}),
        preprocessor=Preprocessor(
            [
                ClassMask(source="optical", output="clouds", band="QA", values=[32]),
                SelectBands(["red", "nir"], targets=["optical"]),
                monthly,
                Stack(inputs=["optical"], output="image"),
            ]
        ),
    )

    result = pipeline(PipelineData(metadata={"region": requested}), **RUN)

    # January has one clear observation. February gets a value from its
    # neighbors, but no clear observation to support a prediction.
    assert head.images[0].shape == (3, 2, 10, 10)
    np.testing.assert_allclose(head.images[0][:, 0, 0, 0], [0, 300 * 31 / 59, 300])
    assert result.prediction is not None
    np.testing.assert_array_equal(result.prediction.class_id[:, 0, 0], [1, 255, 1])


def test_cloud_mask_must_be_boolean_on_the_output_grid_in_spatial_order():
    scene = build_scene(times=None)
    image = scene.gs.to_array()
    clouds = scene.red > 2
    predictor = SegmentationPredictor(
        {0: "water", 1: "trees"}, Chipping(10), nodata=255, invalid_mask="clouds"
    )
    model = ModelChain(head=BandLogits())

    def predict(mask):
        data = PipelineData({"image": image, "clouds": mask})
        predictor(data, model, staging_folder=None, **RUN)

    with pytest.raises(ValueError, match="boolean DataArray"):
        predict(clouds.astype("uint8"))
    with pytest.raises(ValueError, match="grid"):
        predict(clouds.assign_coords(x=clouds.x + 20))
    with pytest.raises(ValueError, match="spatial dimensions"):
        predict(clouds.transpose("x", "y"))


def test_cloud_mask_cannot_change_sample_dates_or_observation_periods():
    dates = pd.to_datetime(["2025-01-01", "2025-02-01"])
    scene = build_scene(times=dates).gs.write_time_bounds("MS")
    image = scene.gs.to_array()
    clouds = scene.red > 2
    predictor = SegmentationPredictor(
        {0: "water", 1: "trees"},
        Chipping(10),
        Sampling("MS"),
        nodata=255,
        invalid_mask="clouds",
    )
    model = ModelChain(head=BandLogits())

    def predict(mask):
        data = PipelineData({"image": image, "clouds": mask})
        predictor(data, model, staging_folder=None, **RUN)

    with pytest.raises(ValueError, match="time labels and bounds"):
        predict(clouds.isel(time=[0]))
    with pytest.raises(ValueError, match="time labels and bounds"):
        predict(clouds.assign_coords(time=dates + pd.Timedelta(days=1)))
    with pytest.raises(ValueError, match="time labels and bounds"):
        predict(
            clouds.assign_coords(
                end_datetime=clouds.end_datetime - np.timedelta64(1, "D")
            )
        )


class SensorDifference(nn.Module):
    inputs = ("optical", "radar")
    outputs = ("estimates",)

    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(1))

    def forward(self, optical: Image, radar: Image) -> Image:
        return self.gain * (optical[:, :1] - radar[:, :1])


def test_cloud_mask_can_follow_one_of_two_sensors_observed_on_different_dates():
    optical = build_scene(times=pd.to_datetime(["2025-02-04"]))
    radar = build_scene(times=pd.to_datetime(["2025-02-08"]))
    data = PipelineData(
        {
            "radar": radar.gs.to_array(),
            "optical": optical.gs.to_array(),
            "clouds": radar.red == 0,
        }
    )
    predictor = RegressionPredictor(
        ["difference"], Chipping(10), Sampling("MS"), invalid_mask="clouds"
    )

    prediction = predictor(
        data, ModelChain(head=SensorDifference()), staging_folder=None, **RUN
    ).prediction

    assert isinstance(prediction, xr.Dataset)
    np.testing.assert_array_equal(prediction.difference.isnull(), radar.red == 0)


def test_two_encoder_inputs_are_sampled_together_after_separate_stacks():
    s2 = build_scene(times=pd.to_datetime(["2025-01-02", "2025-02-04"]))
    s1 = build_scene(times=pd.to_datetime(["2025-02-08", "2025-03-09"]))
    recipe = Preprocessor(
        [
            Composite("MS", "mean", targets=["s2", "s1"]),
            Stack(output="optical", inputs=["s2"]),
            Stack(output="radar", inputs=["s1"]),
        ]
    )
    predictor = RegressionPredictor(["difference"], Chipping(8), Sampling("MS"))

    result = predictor(
        recipe(PipelineData({"s2": s2, "s1": s1})),
        ModelChain(head=SensorDifference()),
        staging_folder=None,
        **RUN,
    ).prediction

    assert isinstance(result, xr.Dataset)
    assert result.time.dt.month.values.tolist() == [2]
    np.testing.assert_allclose(
        result.difference.isel(time=0), s2.red.isel(time=1) - s1.red.isel(time=0)
    )
