"""TensorDict execution, module reuse and release keys."""

import __main__
import pickle
from copy import deepcopy

import pytest
import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictModuleBase, TensorDictSequential

import geosave as gs
from geosave.geodata.raster.context.temporal import read_year
from geosave.ml.torch import Model, ModelBuilder, Module


def test_batched_tensordict_and_keyword_calls_share_the_same_modules():
    model = gs.create_torch_model(
        "segmentation", encoder="small_cnn", input_size=64
    ).eval()
    assert isinstance(model, TensorDictSequential)
    assert isinstance(model["encoder"], TensorDictModuleBase)

    image = torch.rand(2, 3, 64, 64, requires_grad=True)
    data = TensorDict({"image": image}, batch_size=[2])
    assert model(data) is data
    torch.testing.assert_close(data["logits"], model(image=image))
    data["logits"].sum().backward()
    assert image.grad is not None

    features = model.select_subsequence(out_keys=["pyramid"])
    assert features["encoder"] is model["encoder"]
    pyramid = features(data)["pyramid"].to_pytree()
    assert len(pyramid) == 4
    torch.testing.assert_close(data[:1]["pyramid"].to_pytree()[0], pyramid[0][:1])
    assert data.to(torch.float64)["pyramid"].to_pytree()[0].dtype == torch.float64


def test_external_inputs_include_context_read_by_a_later_module():
    class Features(Module):
        in_keys = ["year"]
        out_keys = ["features"]

    class Head(Module):
        in_keys = ["features", "date"]
        out_keys = ["logits"]
        context = {"date": read_year}

    model = Model({"features": Features(), "head": Head()})

    assert model.in_keys == ["year", "date"]
    assert model.context == {"date": read_year}


def test_training_copies_keep_independent_weights():
    model = gs.create_torch_model("classification", encoder="small_cnn").eval()
    image = torch.rand(2, 3, 64, 64)
    for clone in (deepcopy(model), pickle.loads(pickle.dumps(model))):
        assert next(clone.parameters()) is not next(model.parameters())
        torch.testing.assert_close(clone(image=image), model(image=image))


def test_model_display_shows_selected_outputs_and_published_values():
    from geosave.ml.torch.models.modules import DenseHead

    projection = torch.nn.Conv2d(4, 8, 1).requires_grad_(False)
    encoder = Module.wrap(
        projection,
        in_keys=["image"],
        out_keys=["feature_map"],
        published={"feature_channels": 8},
    )
    model = (
        ModelBuilder()
        .add("encoder", encoder)
        .add("head", DenseHead, out_channels=3)
        .build(selected_out_keys=["feature_map", "logits"])
    )

    display = repr(model)
    assert "Model(image) → feature_map, logits" in display
    assert "encoder · Conv2d" in display
    assert "head · DenseHead" in display
    assert "feature_channels = 8" in display
    assert "67 total" in display
    assert "27 trainable" in display


def test_direct_model_records_live_modules_and_round_trips_their_keys(tmp_path):
    from geosave.ml.torch.models.modules import ClassificationHead, SmallCNN

    encoder = SmallCNN(4, input_size=32, width=8)
    head = ClassificationHead(3, encoder.pyramid_channels)
    model = Model(
        modules={"encoder": encoder, "head": head},
        selected_out_keys=["pyramid", "logits"],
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
    assert head.init_args["pyramid_channels"] == [8, 16, 32, 64]

    model.save_pretrained(tmp_path)
    restored = Model.from_pretrained(tmp_path, local_files_only=True).eval()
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
    model = Model({"head": NotebookHead(out_channels=2, feature_channels=4)})

    with pytest.warns(
        UserWarning, match=r"__main__\.NotebookHead.*class_path.*config\.json"
    ):
        model.save_pretrained(tmp_path)

    restored = Model.from_pretrained(tmp_path, local_files_only=True)
    torch.testing.assert_close(restored.state_dict(), model.state_dict())


class Scale(torch.nn.Module):
    def __init__(self, factor: float):
        super().__init__()
        self.factor = factor

    def to_config(self):
        return {"factor": self.factor}

    def forward(self, image):
        return image * self.factor


def test_wrapped_network_publishes_to_a_native_head_and_rebuilds():
    from geosave.ml.torch.models.modules import DenseHead

    encoder = Module.wrap(
        Scale(2.5),
        in_keys=["image"],
        out_keys=["feature_map"],
        published={"feature_channels": 3},
    )
    model = (
        ModelBuilder()
        .add("encoder", encoder)
        .add("head", DenseHead, out_channels=2)
        .build()
    )
    assert model.out_keys == ["logits"]
    assert model.config["modules"]["head"]["init_args"]["feature_channels"] == 3

    recipe = model.config
    recipe["modules"]["head"]["init_args"].pop("feature_channels")
    rebuilt = Model.from_config(recipe)
    assert rebuilt.config == model.config

    image = torch.ones(2, 3, 8, 8)
    assert rebuilt(image=image).shape == (2, 2, 8, 8)
    torch.testing.assert_close(rebuilt["encoder"](image=image), image * 2.5)
