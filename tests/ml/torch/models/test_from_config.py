from __future__ import annotations

import json
from copy import deepcopy
from typing import Annotated
from uuid import uuid4

import pytest
import torch
from huggingface_hub import HfApi
from torch import nn

from geosave.ml.torch import ModelBuilder, Module
from geosave.ml.torch.models.published import Published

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

    def forward(self, image):
        return image * self.factor


class Decoder(Module):
    in_keys = ["features"]
    out_keys = ["decoded"]

    feature_channels: Published[int]

    def __init__(self, feature_channels: int) -> None:
        super().__init__()
        self.feature_channels = feature_channels * 3

    def forward(self, features):
        return features + 1


class Head(Module):
    in_keys = ["features"]
    out_keys = ["logits"]

    def __init__(self, feature_channels: int) -> None:
        super().__init__()
        self.feature_channels = feature_channels

    def forward(self, features):
        return features + self.feature_channels


class DecodedHead(Module):
    in_keys = ["decoded"]
    out_keys = ["logits"]

    def __init__(self, feature_channels: int, input_size: int) -> None:
        super().__init__()
        self.feature_channels = feature_channels
        self.input_size = input_size

    def forward(self, decoded):
        return decoded + self.feature_channels


def test_from_config_restores_resolved_values() -> None:
    modules = {
        "encoder": {"class_path": f"{__name__}.Encoder"},
        "head": {
            "class_path": f"{__name__}.Head",
            "init_args": {"feature_channels": 2},
        },
    }
    config = json.loads(json.dumps(modules))
    original = deepcopy(config)

    model = Module.from_config(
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
    model = (
        ModelBuilder()
        .add("encoder", Encoder)
        .add("decoder", Decoder)
        .add("head", DecodedHead)
        .build()
    )

    head = model["head"]
    assert isinstance(head, DecodedHead)
    # The decoder republishes the width; only the encoder publishes the size.
    assert head.feature_channels == 6
    assert head.input_size == 8


def test_explicit_arguments_override_published_values() -> None:
    model = Module.from_config(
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
    with pytest.raises(TypeError, match="missing.*feature_channels"):
        ModelBuilder().add("decoder", Decoder, featre_channels=7)


def test_any_stage_name_selects_by_class_path() -> None:
    model = Module.from_config(
        {
            "modules": {"backbone": {"class_path": f"{__name__}.Encoder"}},
        }
    )

    assert isinstance(model["backbone"], Encoder)


def test_config_leaves_omitted_arguments_to_the_constructor() -> None:
    model = Module.from_config(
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

    model = (
        ModelBuilder()
        .add("encoder", encoder)
        .add("head", head)
        .build(
            selected_out_keys=["logits"],
        )
    )

    assert model["encoder"] is encoder
    assert model["head"] is head
    assert model(image=torch.tensor(3.0)).item() == 11.0
    assert Module.from_config(model.config).config == model.config


def test_a_saved_model_loads_back_with_its_weights(tmp_path) -> None:
    model = (
        ModelBuilder()
        .add("encoder", Encoder)
        .add("decoder", Decoder)
        .add("head", DecodedHead)
        .build()
    )
    encoder = model["encoder"]
    assert isinstance(encoder, Encoder)
    with torch.no_grad():
        encoder.factor.fill_(5.0)

    model.save_pretrained(tmp_path)
    loaded = Module.from_pretrained(tmp_path)

    assert (tmp_path / "model.safetensors").is_file()
    assert json.loads((tmp_path / "config.json").read_text()) == model.config
    assert "library_name: geosave" in (tmp_path / "README.md").read_text()
    # features = 5 * 3; decoded = 16; the head adds the decoder's width, 6.
    assert loaded(image=torch.tensor(3.0)).item() == 22.0
    assert model(image=torch.tensor(3.0)).item() == 22.0


@pytest.mark.parametrize("encoder", ["small_cnn", "dinov3"])
def test_a_saved_library_model_predicts_the_same_after_loading(tmp_path, encoder):
    from geosave.ml.torch.models.modules import SmallCNN, Unet, DINOv3, DPT, DenseHead

    builder = ModelBuilder()
    if encoder == "small_cnn":
        builder.add("encoder", SmallCNN, input_size=64).add("decoder", Unet)
    else:
        builder.add(
            "encoder",
            DINOv3,
            weights="vit_small_patch16_dinov3.lvd1689m",
            input_size=64,
            pretrained=False,
        ).add("decoder", DPT)
    model = builder.add("head", DenseHead, out_channels=3).build().eval()
    image = torch.rand(1, 3, 64, 64)

    model.save_pretrained(tmp_path)
    loaded = Module.from_pretrained(tmp_path).eval()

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
    from geosave import create_torch_model

    model = create_torch_model(
        "segmentation", encoder="small_cnn", input_size=64, num_classes=3
    ).eval()
    image = torch.rand(1, 3, 64, 64)

    try:
        model.push_to_hub(repo_id, private=True)
        info = api.model_info(repo_id)
        loaded = Module.from_pretrained(repo_id, revision=info.sha).eval()

        assert info.private
        assert loaded.config == model.config
        torch.testing.assert_close(loaded(image=image), model(image=image))
    finally:
        api.delete_repo(repo_id, missing_ok=True)


def test_nested_model_publishes_and_restores_its_selected_outputs(tmp_path):
    backbone = (
        ModelBuilder()
        .add("encoder", Encoder, feature_channels=3)
        .add("decoder", Decoder)
        .build(selected_out_keys=["decoded", "features"])
    )
    model = ModelBuilder().add("backbone", backbone).add("head", DecodedHead).build()
    assert model["backbone"] is backbone
    assert model["head"].feature_channels == 9
    assert model["head"].input_size == 8

    model.save_pretrained(tmp_path)
    restored = Module.from_pretrained(tmp_path, local_files_only=True)

    assert isinstance(restored, Module)
    assert restored.required_in_keys == ["image"]
    assert restored["backbone"].out_keys == ["decoded", "features"]
    assert restored(image=torch.tensor(3.0)).item() == 16.0
