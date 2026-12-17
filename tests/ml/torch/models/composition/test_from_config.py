from __future__ import annotations

import json
from copy import deepcopy
from typing import Annotated
from uuid import uuid4

import pytest
import torch
from huggingface_hub import HfApi
from tensordict.nn import dispatch
from torch import nn

from geosave.ml.torch import Module
from geosave.ml.torch.models.composition.model import Model
from geosave.ml.torch.models.composition.published import Published

Features = Annotated[torch.Tensor, "features"]
Decoded = Annotated[torch.Tensor, "decoded"]


class Encoder(Module):
    in_keys = ["image"]
    out_keys = ["features"]

    feature_channels: Published[int]
    input_size: Published[int]

    def __init__(
        self, feature_channels: int = 2, input_size: int = 8, pretrained: bool = True
    ) -> None:
        super().__init__()
        self.feature_channels = feature_channels
        self.input_size = input_size
        self.factor = nn.Parameter(torch.tensor(2.0))

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict):
        image = tensordict["image"]
        tensordict["features"] = image * self.factor
        return tensordict


class Decoder(Module):
    in_keys = ["features"]
    out_keys = ["decoded"]

    feature_channels: Published[int]

    def __init__(self, feature_channels: int) -> None:
        super().__init__()
        self.feature_channels = feature_channels * 3

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict):
        features = tensordict["features"]
        tensordict["decoded"] = features + 1
        return tensordict


class Head(Module):
    in_keys = ["features"]
    out_keys = ["logits"]

    def __init__(self, feature_channels: int) -> None:
        super().__init__()
        self.feature_channels = feature_channels

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict):
        features = tensordict["features"]
        tensordict["logits"] = features + self.feature_channels
        return tensordict


class DecodedHead(Module):
    in_keys = ["decoded"]
    out_keys = ["logits"]

    def __init__(self, feature_channels: int, input_size: int) -> None:
        super().__init__()
        self.feature_channels = feature_channels
        self.input_size = input_size

    @dispatch(auto_batch_size=False)
    def forward(self, tensordict):
        decoded = tensordict["decoded"]
        tensordict["logits"] = decoded + self.feature_channels
        return tensordict


def test_from_config_wires_published_values() -> None:
    modules = {
        "encoder": {"class_path": f"{__name__}.Encoder"},
        "head": {"class_path": f"{__name__}.Head"},
    }
    config = json.loads(json.dumps(modules))
    original = deepcopy(config)

    model = Model.from_config(
        {
            "modules": config,
            "selected_out_keys": ["logits"],
        }
    )
    result = model(image=torch.tensor(3.0))

    assert isinstance(result, torch.Tensor)
    assert result.item() == 8.0
    result.backward()
    encoder = model["encoder"]
    assert isinstance(encoder, Encoder)
    assert encoder.factor.grad is not None
    assert encoder.factor.grad.item() == 3.0
    assert config == original


def test_the_latest_publisher_supplies_an_argument() -> None:
    model = Model.from_config(
        {
            "modules": {
                "encoder": {"class_path": f"{__name__}.Encoder"},
                "decoder": {"class_path": f"{__name__}.Decoder"},
                "head": {"class_path": f"{__name__}.DecodedHead"},
            },
            "selected_out_keys": ["logits"],
        }
    )

    head = model["head"]
    assert isinstance(head, DecodedHead)
    # The decoder republishes the width; only the encoder publishes the size.
    assert head.feature_channels == 6
    assert head.input_size == 8


def test_explicit_arguments_override_published_values() -> None:
    model = Model.from_config(
        {
            "modules": {
                "encoder": {"class_path": f"{__name__}.Encoder"},
                "head": {
                    "class_path": f"{__name__}.Head",
                    "init_args": {"feature_channels": 7},
                },
            },
            "selected_out_keys": ["logits"],
        }
    )

    head = model["head"]
    assert isinstance(head, Head)
    assert head.feature_channels == 7


def test_extra_arguments_do_not_supply_a_missing_required_parameter() -> None:
    with pytest.raises(TypeError, match="missing.*feature_channels") as caught:
        Model.from_config(
            {
                "modules": {
                    "decoder": {
                        "class_path": f"{__name__}.Decoder",
                        "init_args": {"featre_channels": 7},
                    }
                },
            }
        )

    assert "decoder" in str(caught.exconly())


def test_any_stage_name_selects_by_class_path() -> None:
    model = Model.from_config(
        {
            "modules": {"backbone": {"class_path": f"{__name__}.Encoder"}},
        }
    )

    assert isinstance(model["backbone"], Encoder)


def test_config_leaves_omitted_arguments_to_the_constructor() -> None:
    model = Model.from_config(
        {
            "modules": {
                "encoder": {"class_path": f"{__name__}.Encoder"},
                "head": {
                    "class_path": f"{__name__}.Head",
                    "init_args": {"feature_channels": 1},
                },
            },
            "selected_out_keys": ["logits"],
        }
    )

    assert model.config == {
        "selected_out_keys": ["logits"],
        "modules": {
            "encoder": {
                "class_path": f"{__name__}.Encoder",
                "init_args": {},
            },
            "head": {
                "class_path": f"{__name__}.Head",
                "init_args": {"feature_channels": 1},
            },
        },
    }


def test_direct_model_uses_the_given_instances_and_records_their_arguments() -> None:
    encoder = Encoder(feature_channels=5)
    head = Head(feature_channels=encoder.feature_channels)

    model = Model(
        {
            "encoder": encoder,
            "head": head,
        },
        selected_out_keys=["logits"],
    )

    assert model["encoder"] is encoder
    assert model["head"] is head
    assert model(image=torch.tensor(3.0)).item() == 11.0
    assert Model.from_config(model.config).config == model.config


def test_from_config_builds_on_the_requested_model_class() -> None:
    class CustomModel(Model):
        pass

    config = {
        "encoder": {"class_path": f"{__name__}.Encoder"},
        "head": {"class_path": f"{__name__}.Head"},
    }
    model = CustomModel.from_config(
        {
            "modules": config,
            "selected_out_keys": ["logits"],
        }
    )

    assert type(model) is CustomModel
    assert model(image=torch.tensor(3.0)).item() == 8.0


def test_a_saved_model_loads_back_with_its_weights(tmp_path) -> None:
    model = Model.from_config(
        {
            "modules": {
                "encoder": {"class_path": f"{__name__}.Encoder"},
                "decoder": {"class_path": f"{__name__}.Decoder"},
                "head": {"class_path": f"{__name__}.DecodedHead"},
            },
            "selected_out_keys": ["logits"],
        }
    )
    encoder = model["encoder"]
    assert isinstance(encoder, Encoder)
    with torch.no_grad():
        encoder.factor.fill_(5.0)

    model.save_pretrained(tmp_path)
    loaded = Model.from_pretrained(tmp_path)

    assert (tmp_path / "model.safetensors").is_file()
    assert json.loads((tmp_path / "config.json").read_text()) == model.config
    assert "library_name: geosave" in (tmp_path / "README.md").read_text()
    # features = 5 * 3; decoded = 16; the head adds the decoder's width, 6.
    assert loaded(image=torch.tensor(3.0)).item() == 22.0
    assert model(image=torch.tensor(3.0)).item() == 22.0


LIBRARY_MODELS = {
    "small_cnn": {
        "encoder": {
            "class_path": "geosave.ml.torch.models.modules.SmallCNN",
            "init_args": {"input_size": 64},
        },
        "decoder": {"class_path": "geosave.ml.torch.models.modules.Unet"},
        "head": {
            "class_path": "geosave.ml.torch.models.modules.DenseHead",
            "init_args": {"out_channels": 3},
        },
    },
    "dinov3": {
        "encoder": {
            "class_path": "geosave.ml.torch.models.modules.DINOv3",
            "init_args": {
                "weights": "vit_small_patch16_dinov3.lvd1689m",
                "pretrained": False,
                "input_size": 64,
            },
        },
        "decoder": {"class_path": "geosave.ml.torch.models.modules.DPT"},
        "head": {
            "class_path": "geosave.ml.torch.models.modules.DenseHead",
            "init_args": {"out_channels": 3},
        },
    },
}


@pytest.mark.parametrize("model_name", list(LIBRARY_MODELS))
def test_a_saved_library_model_predicts_the_same_after_loading(
    tmp_path, model_name: str
) -> None:
    model = Model.from_config(
        {
            "modules": LIBRARY_MODELS[model_name],
            "selected_out_keys": ["logits"],
        }
    ).eval()
    image = torch.rand(1, 3, 64, 64)

    model.save_pretrained(tmp_path)
    loaded = Model.from_pretrained(tmp_path).eval()

    assert loaded.config == model.config
    torch.testing.assert_close(loaded(image=image), model(image=image))


@pytest.mark.integration
def test_a_pushed_model_loads_back_from_the_hub() -> None:
    api = HfApi()
    try:
        user = api.whoami()["name"]
    except Exception:
        pytest.skip("Not logged in to the Hugging Face Hub")

    repo_id = f"{user}/geosave-model-test-{uuid4().hex[:8]}"
    model = Model.from_config(
        {
            "modules": LIBRARY_MODELS["small_cnn"],
            "selected_out_keys": ["logits"],
        }
    ).eval()
    image = torch.rand(1, 3, 64, 64)

    try:
        model.push_to_hub(repo_id, private=True)
        info = api.model_info(repo_id)
        loaded = Model.from_pretrained(repo_id, revision=info.sha).eval()

        assert info.private
        assert loaded.config == model.config
        torch.testing.assert_close(loaded(image=image), model(image=image))
    finally:
        api.delete_repo(repo_id, missing_ok=True)
