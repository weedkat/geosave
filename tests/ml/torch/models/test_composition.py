"""TensorDict execution, module reuse and release keys."""

import pickle
from copy import deepcopy

import pytest
import torch
from tensordict import TensorDict

import __main__
import geosave as gs
from geosave.ml.torch import ModelBuilder, Module, Published


def test_batched_tensordict_and_keyword_calls_share_the_same_modules():
    model = gs.create_torch_model(
        "segmentation", encoder="small_cnn", input_size=64
    ).eval()
    assert isinstance(model, Module)
    assert isinstance(model["encoder"], Module)

    image = torch.rand(2, 3, 64, 64, requires_grad=True)
    data = TensorDict({"image": image}, batch_size=[2])
    assert model(data) is data
    torch.testing.assert_close(data["logits"], model(image=image))
    data["logits"].sum().backward()
    assert image.grad is not None

    features = Module({"encoder": model["encoder"]})
    assert features["encoder"] is model["encoder"]
    pyramid = features(data)["pyramid"].to_pytree()
    assert len(pyramid) == 4
    torch.testing.assert_close(data[:1]["pyramid"].to_pytree()[0], pyramid[0][:1])
    assert data.to(torch.float64)["pyramid"].to_pytree()[0].dtype == torch.float64


def test_later_required_input_takes_precedence_over_an_optional_input():
    class Features(Module):
        in_keys = ["image"]
        opt_in_keys = ("date", "location")
        out_keys = ["features"]

    class Head(Module):
        in_keys = ["features", "date"]
        out_keys = ["logits"]

    model = ModelBuilder().add("features", Features()).add("head", Head()).build()

    assert model.in_keys == ["image", "date", "location"]
    assert model.required_in_keys == ["image", "date"]


def test_training_copies_keep_independent_weights():
    model = gs.create_torch_model("classification", encoder="small_cnn").eval()
    image = torch.rand(2, 3, 64, 64)
    for clone in (deepcopy(model), pickle.loads(pickle.dumps(model))):
        assert next(clone.parameters()) is not next(model.parameters())
        torch.testing.assert_close(clone(image=image), model(image=image))


def test_model_display_shows_selected_outputs_and_published_values():
    from geosave.ml.torch.models.modules import DenseHead

    class Projection(torch.nn.Conv2d):
        feature_channels: Published[int] = 8

    projection = Projection(4, 8, 1).requires_grad_(False)
    model = (
        ModelBuilder()
        .add(
            "encoder",
            Module(projection, in_keys=["image"], out_keys=["feature_map"]),
        )
        .add("head", DenseHead, out_channels=3)
        .build(selected_out_keys=["feature_map", "logits"])
    )

    display = repr(model)
    assert "Module(image) → feature_map, logits" in display
    assert "encoder · Module" in display
    assert "head · DenseHead" in display
    assert "feature_channels = 8" in display
    assert "67 total" in display
    assert "27 trainable" in display


def test_direct_model_records_live_modules_and_round_trips_their_keys(tmp_path):
    from geosave.ml.torch.models.modules import ClassificationHead, SmallCNN

    encoder = SmallCNN(4, input_size=32, width=8)
    head = ClassificationHead(3, encoder.pyramid_channels)
    model = Module(
        {"encoder": encoder, "head": head}, selected_out_keys=["pyramid", "logits"]
    ).eval()

    recipe = model.config
    assert recipe["selected_out_keys"] == ["pyramid", "logits"]
    assert list(recipe["modules"]) == ["encoder", "head"]
    assert recipe["modules"]["encoder"]["init_args"] == {
        "in_channels": 4,
        "width": 8,
        "input_size": 32,
    }
    assert (
        recipe["modules"]["head"]["init_args"]["pyramid_channels"]
        == encoder.pyramid_channels
    )
    recipe["modules"]["head"]["init_args"]["pyramid_channels"].clear()
    assert head.init_args is not None
    assert head.init_args["pyramid_channels"] == [8, 16, 32, 64]

    model.save_pretrained(tmp_path)
    restored = Module.from_pretrained(tmp_path, local_files_only=True).eval()
    torch.testing.assert_close(
        restored.state_dict(), model.state_dict(), rtol=0, atol=0
    )
    assert restored.in_keys == ["image"]
    assert restored.out_keys == model.out_keys == ["pyramid", "logits"]
    image = torch.rand(2, 4, 32, 32)
    pyramid, logits = model(image=image)
    restored_pyramid, restored_logits = restored(image=image)
    torch.testing.assert_close(restored_pyramid.to_pytree(), pyramid.to_pytree())
    torch.testing.assert_close(restored_logits, logits)


def test_saving_notebook_class_warns_and_allows_same_session_reload(
    tmp_path, monkeypatch
):
    from geosave.ml.torch.models.modules import DenseHead

    class NotebookHead(DenseHead):
        __module__ = "__main__"
        __qualname__ = "NotebookHead"

    monkeypatch.setattr(__main__, "NotebookHead", NotebookHead, raising=False)
    model = (
        ModelBuilder()
        .add("head", NotebookHead(out_channels=2, feature_channels=4))
        .build()
    )

    with pytest.warns(
        UserWarning, match=r"__main__\.NotebookHead.*class_path.*config\.json"
    ):
        model.save_pretrained(tmp_path)

    restored = Module.from_pretrained(tmp_path, local_files_only=True)
    torch.testing.assert_close(restored.state_dict(), model.state_dict())


class Scale(torch.nn.Module):
    feature_channels: Published[int] = 3

    def __init__(self, factor: float):
        super().__init__()
        self.factor = factor

    def forward(self, image):
        return image * self.factor


def test_wrapped_network_publishes_to_a_native_head_and_rebuilds():
    from geosave.ml.torch.models.modules import DenseHead

    model = (
        ModelBuilder()
        .add(
            "encoder",
            Module(
                Scale(2.5),
                in_keys=["image"],
                out_keys=["feature_map"],
                init_args={"factor": 2.5},
            ),
        )
        .add("head", DenseHead, out_channels=2)
        .build()
    )
    assert model.out_keys == ["logits"]
    assert model.config["modules"]["head"]["init_args"]["feature_channels"] == 3

    recipe = model.config
    assert recipe["modules"]["encoder"]["init_args"] == {"factor": 2.5}
    rebuilt = Module.from_config(recipe)
    assert rebuilt.config == model.config

    image = torch.ones(2, 3, 8, 8)
    assert rebuilt(image=image).shape == (2, 2, 8, 8)
    torch.testing.assert_close(rebuilt["encoder"](image=image), image * 2.5)


class DatedImage(Module):
    in_keys = ["image"]
    opt_in_keys = ("day",)
    out_keys = ["features"]

    def forward(self, image, day=None):
        return image if day is None else image + day


def test_nested_optional_input_can_be_supplied_or_omitted_after_reload():
    nested = Module({"dated": DatedImage()})
    model = Module.from_config(Module({"backbone": nested}).to_config())
    assert model.required_in_keys == ["image"]
    assert model.opt_in_keys == ("day",)
    image = torch.ones(2)
    torch.testing.assert_close(model(image=image), image)
    result = model(image=image, day=torch.tensor([1, 2]))
    torch.testing.assert_close(result, torch.tensor([2.0, 3.0]))


def test_plain_torch_network_round_trips_explicit_constructor_and_weights(tmp_path):
    args = {"in_features": 3, "out_features": 2, "bias": False}
    network = torch.nn.Linear(**args)
    model = Module(network, in_keys=["pixels"], out_keys=["features"], init_args=args)
    assert set(model.to_config()) == {"class_path", "init_args", "in_keys", "out_keys"}
    args.clear()

    pixels = torch.randn(4, 3)
    model.save_pretrained(tmp_path)
    restored = Module.from_pretrained(tmp_path, local_files_only=True)
    assert restored.to_config() == model.to_config()
    torch.testing.assert_close(restored(pixels=pixels), network(pixels))


def test_builder_can_mix_saved_and_live_steps():
    from geosave.ml.torch.models.modules import ClassificationHead, SmallCNN

    encoder = SmallCNN(in_channels=3, width=8)
    builder = ModelBuilder().add("encoder", Module.from_config(encoder.to_config()))
    encoder_only = builder.build()
    model = builder.add("head", ClassificationHead, num_classes=2).build()

    assert list(encoder_only.components) == ["encoder"]
    assert model["encoder"] is encoder_only["encoder"]
    assert model(image=torch.randn(2, 3, 32, 32)).shape == (2, 2)


def test_nested_composition_routes_a_pyramid_as_one_value():
    from geosave.ml.torch.models.modules import ClassificationHead, SmallCNN

    encoder = SmallCNN(width=8)
    head = ClassificationHead(3, encoder.pyramid_channels)
    model = Module({"encoder": encoder, "readout": Module({"head": head})}).eval()
    image = torch.rand(2, 3, 32, 32)
    torch.testing.assert_close(model(image=image), head(encoder(image)))
    assert len(list(model.state_dict())) == len(encoder.state_dict()) + len(
        head.state_dict()
    )


def test_nested_composition_receives_geotensor_as_image(tmp_path):
    from geosave.geodata.raster.torch.geotensor import GeoTensor

    image = GeoTensor(
        tensor=torch.rand(2, 3, 8, 8),
        transform=torch.eye(3, dtype=torch.float64).repeat(2, 1, 1),
        crs=None,
        batch_size=[2],
    )
    pool = Module(
        torch.nn.AvgPool2d(2),
        in_keys=["image"],
        out_keys=["features"],
        init_args={"kernel_size": 2},
    )
    model = Module({"encoder": Module({"pool": pool})})
    model.save_pretrained(tmp_path)
    restored = Module.from_pretrained(tmp_path, local_files_only=True)

    expected = torch.nn.functional.avg_pool2d(image.tensor, 2)
    torch.testing.assert_close(restored(image=image), expected)
    torch.testing.assert_close(pool(image), expected)
    batch = TensorDict({"image": image}, batch_size=[2])
    assert pool(batch) is batch
    torch.testing.assert_close(batch["features"], expected)
    assert isinstance(batch["image"], GeoTensor)
