"""Build the four task defaults and release a registered custom architecture."""

import pytest
import torch
from tensordict.nn import dispatch
from torch import nn

import geosave as gs
from geosave.ml.torch import Module, models


def test_task_defaults_run_without_weights():
    image = torch.rand(1, 3, 224, 224)
    with torch.inference_mode():
        logits = gs.create_torch_model("segmentation").eval()(image=image)
        scores = gs.create_torch_model("classification").eval()(image=image)
        estimates = gs.create_torch_model("regression").eval()(image=image)
        detections = gs.create_torch_model("detection").eval()(image=image)

    assert logits.shape == (1, 2, 224, 224)
    assert scores.shape == (1, 2)
    assert estimates.shape == (1, 1, 224, 224)
    assert len(detections) == 1
    assert detections[0]["boxes"].shape == (len(detections[0]["labels"]), 4)
    assert detections[0]["scores"].shape == detections[0]["labels"].shape


def test_dense_tasks_share_the_same_network_for_equal_output_counts():
    segmenter = gs.create_torch_model("segmentation", num_classes=3)
    regressor = gs.create_torch_model("regression", out_channels=3)
    assert segmenter.config == regressor.config
    assert isinstance(segmenter["encoder"], models.modules.ResNet18)
    assert segmenter.config["modules"]["decoder"]["init_args"]["vit_adapter"] is False


def test_biomass_is_only_available_for_regression():
    available = models.list_models().index
    assert ("regression", "ibm_granite_biomass") in available
    assert ("segmentation", "ibm_granite_biomass") not in available
    with pytest.raises(KeyError, match="Unknown segmentation architecture"):
        gs.create_torch_model("segmentation", architecture="ibm_granite_biomass")


def test_detector_checks_the_common_input_band_count():
    with pytest.raises(ValueError, match="in_channels=3"):
        gs.create_torch_model("detection", in_channels=4)


def test_component_names_are_scoped_by_role():
    with pytest.raises(KeyError, match="Unknown encoder.*unet"):
        gs.create_torch_model("segmentation", encoder="unet")
    with pytest.raises(KeyError, match="Unknown regression architecture"):
        gs.create_torch_model("regression", architecture="faster_rcnn")
    with pytest.raises(TypeError, match="out_channels"):
        gs.create_torch_model("segmentation", out_channels=2)  # pyright: ignore[reportArgumentType,reportCallIssue]


def test_regression_release_preserves_output_count_and_shared_unit():
    model = gs.create_torch_model(
        "regression", out_channels=2, input_size=64, head_args={"shared_unit": "kg"}
    )
    assert model["head"].out_keys == ["logits"]
    restored = models.Model.from_config(model.config)
    head = restored["head"]
    assert isinstance(head, models.modules.DenseHead)
    assert restored(image=torch.rand(1, 3, 64, 64)).shape == (1, 2, 64, 64)
    assert head.shared_unit == "kg"
    with pytest.raises(ValueError, match="out_channels"):
        gs.create_torch_model("regression", out_channels=0)


@pytest.mark.parametrize("task", ["segmentation", "regression"])
def test_unsupported_factory_and_encoder_arguments_are_ignored(
    task,
):
    model = gs.create_torch_model(
        task,
        encoder="small_cnn",
        in_channels=4,
        pretrained=True,
        encoder_weights="unused",
        encoder_args={"pretraind": True},
    )
    arguments = model.config["modules"]["encoder"]["init_args"]
    assert arguments["in_channels"] == 4
    assert "pretrained" not in arguments
    assert "weights" not in arguments
    assert "pretraind" not in arguments


class VariantEncoder(models.modules.SmallCNN):
    config_overrides = {"pretrained": False}

    def __init__(self, weights: str = "default", pretrained: bool = True):
        super().__init__()
        self.variant = weights
        self.loaded = pretrained


def test_encoder_settings_reach_declared_parameters_and_respect_explicit_args(
    monkeypatch,
):
    monkeypatch.setattr(models.ENCODER, "_classes", {})
    models.ENCODER.register("variant")(VariantEncoder)
    model = gs.create_torch_model(
        "classification", encoder="variant", encoder_weights="tiny"
    )
    encoder = model["encoder"]
    assert isinstance(encoder, VariantEncoder)
    assert encoder.variant == "tiny"
    assert encoder.loaded is False

    model = gs.create_torch_model(
        "segmentation",
        encoder="variant",
        encoder_weights="tiny",
        encoder_args={"weights": "custom", "pretrained": True},
    )
    encoder = model["encoder"]
    assert isinstance(encoder, VariantEncoder)
    assert encoder.variant == "custom"
    assert encoder.loaded is True


class PixelClassifier(Module):
    in_keys = ["image"]
    out_keys = ["logits"]

    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.head = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict):
        image = tensordict["image"]
        tensordict["logits"] = self.head(image)
        return tensordict


def test_release_uses_importable_class_after_custom_registry_is_gone(
    tmp_path, monkeypatch
):
    with monkeypatch.context() as scoped:
        scoped.setattr(models.SEGMENTATION, "_classes", {})
        models.SEGMENTATION.register("pixel")(PixelClassifier)
        assert ("segmentation", "pixel") in models.list_models().index
        assert ("regression", "pixel") not in models.list_models().index
        model = gs.create_torch_model(
            "segmentation",
            architecture="pixel",
            in_channels=4,
            num_classes=3,
        )
        model.save_pretrained(tmp_path)

    loaded = models.Model.from_pretrained(tmp_path, local_files_only=True)
    assert isinstance(loaded["model"], PixelClassifier)
    image = torch.rand(2, 4, 16, 16)
    torch.testing.assert_close(loaded(image=image), model(image=image))


def test_direct_segmentation_factory_and_config_build_the_same_model():
    from geosave.ml.torch import create_segmentation_model

    encoder_args = {"width": 8, "in_channels": 4}
    decoder_args = {"use_norm": False}
    head_args = {"dropout": 0.1}

    model = create_segmentation_model(
        encoder="small_cnn",
        input_size=64,
        num_classes=3,
        encoder_args=encoder_args,
        decoder_args=decoder_args,
        head_args=head_args,
    )
    encoder = model["encoder"]
    assert isinstance(encoder, models.modules.SmallCNN)
    assert encoder.init_args == {"in_channels": 4, "input_size": 64, "width": 8}
    assert (
        model.config["modules"]["decoder"]["init_args"]["pyramid_channels"]
        == encoder.pyramid_channels
    )
    assert model.config["modules"]["decoder"]["init_args"]["use_norm"] is False
    assert model.config["modules"]["head"]["init_args"]["input_size"] == 64
    assert model.config["modules"]["head"]["init_args"]["dropout"] == 0.1

    assert encoder_args == {"width": 8, "in_channels": 4}
    assert decoder_args == {"use_norm": False}
    assert head_args == {"dropout": 0.1}

    rebuilt = models.Model.from_config(model.config)
    assert rebuilt.config == model.config
    assert rebuilt(image=torch.rand(2, 4, 64, 64)).shape == (2, 3, 64, 64)


def test_release_restores_weights_without_requesting_pretraining_again(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(models.ENCODER, "_classes", {})
    models.ENCODER.register("variant")(VariantEncoder)
    model = gs.create_torch_model("classification", encoder="variant", pretrained=True)

    model.save_pretrained(tmp_path)
    restored = models.Model.from_pretrained(tmp_path, local_files_only=True)

    encoder = model["encoder"]
    assert isinstance(encoder, VariantEncoder)
    assert encoder.loaded is True
    assert restored["encoder"].loaded is False
    assert encoder.init_args["pretrained"] is True
    assert model.config["modules"]["encoder"]["init_args"]["pretrained"] is False


def test_factory_can_use_a_local_encoder_without_an_import_path(monkeypatch):
    class LocalEncoder(models.modules.SmallCNN):
        pass

    monkeypatch.setattr(models.ENCODER, "_classes", {})
    models.ENCODER.register("local")(LocalEncoder)
    model = gs.create_torch_model("classification", encoder="local", num_classes=3)

    assert isinstance(model["encoder"], LocalEncoder)
    assert model(image=torch.rand(2, 3, 32, 32)).shape == (2, 3)
