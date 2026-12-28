from __future__ import annotations

import pytest

from geosave.ml.torch import Module, ModuleInfo, describe_module, list_modules
from geosave.ml.torch.models.published import Published
from geosave.ml.torch.models.registry import Registry


class Encoder(Module):
    in_keys = ["image"]
    out_keys = ["features", "tokens"]

    feature_channels: Published[int]

    def __init__(self, feature_channels: int = 2) -> None:
        super().__init__()
        self.feature_channels = feature_channels


class Decoder(Module):
    in_keys = ["features", "tokens"]
    out_keys = ["decoded"]

    def __init__(self, feature_channels: int, depth: int) -> None:
        super().__init__()


class Head(Module):
    in_keys = ["decoded"]
    out_keys = ["logits"]

    def __init__(self, feature_channels: int) -> None:
        super().__init__()


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> Registry:
    registry = Registry()
    registry.register("tiny")(Encoder)
    registry.register("decode")(Decoder)
    registry.register("logits")(Head)
    monkeypatch.setattr(
        "geosave.ml.torch.models.catalog._COMPONENTS", {"custom": registry}
    )
    return registry


def test_list_modules_shows_registered_classes_and_forward_keys(registry: Registry):
    modules = list_modules(family="custom").loc["custom"]

    assert modules.loc["tiny", "class"] == "Encoder"
    assert modules.loc["tiny", "inputs"] == "image"
    assert modules.loc["tiny", "outputs"] == "features, tokens"


def test_description_keeps_requirements_supplied_by_other_modules(registry: Registry):
    encoder = describe_module("tiny")
    assert encoder.publishes == {"feature_channels": int}
    assert encoder.optional_args["feature_channels"].default == 2

    decoder = describe_module("DECODE")
    assert isinstance(decoder, ModuleInfo)
    assert decoder.cls is Decoder
    assert decoder.inputs == ("features", "tokens")
    assert decoder.outputs == ("decoded",)
    assert list(decoder.required_args) == ["feature_channels", "depth"]
    assert not decoder.optional_args


def test_description_includes_class_documentation_and_key_matches():
    info = describe_module("unet", family="decoder")

    assert "small_cnn" in info.before
    assert "dense" in info.after
    assert "small_cnn" not in describe_module("dpt").before
    display = repr(info)
    assert "pyramid_channels: list[int]" in display
    assert "feature_channels: int" in display
    assert "dense" in display
    assert info.cls.__doc__ and info.cls.__doc__.splitlines()[0] in display


def test_description_without_neighbors(registry: Registry):
    class Alone(Module):
        in_keys = ["pixels"]
        out_keys = ["total"]

    registry.register("alone")(Alone)
    info = describe_module("alone")
    assert not info.before and not info.after


def test_connections_require_all_inputs_under_their_declared_keys(registry: Registry):
    class FeaturesOnly(Module):
        in_keys = ["image"]
        out_keys = ["features"]

    class Renamed(Module):
        in_keys = ["image"]
        out_keys = ["hidden", "tokens"]

    registry.register("features_only")(FeaturesOnly)
    registry.register("renamed")(Renamed)

    info = describe_module("decode")

    assert info.before == ("tiny",)
    assert info.after == ("logits",)


def test_encoder_weights_show_variants_and_constructor_defaults() -> None:
    from geosave.ml.torch import list_encoder_weights, models

    variants = models.list_encoder_weights()
    assert ("dinov3", "vit_small_patch16_dinov3.lvd1689m") in variants.index
    assert variants.loc[("clay", "clay_v15_large"), "default"]

    prithvi = list_encoder_weights("prithvi")
    assert prithvi.equals(variants.loc["prithvi"])
    assert prithvi.index[prithvi["default"]].tolist() == ["prithvi_eo_v2_300"]
    assert list_encoder_weights("small_cnn").empty
    with pytest.raises(KeyError, match="Unknown encoder"):
        list_encoder_weights("unknown")


@pytest.mark.parametrize(
    ("name", "coordinates"),
    [
        ("prithvi_tl", ("temporal_coords", "location_coords")),
        ("clay_tl", ("time", "latlon")),
    ],
)
def test_catalog_separates_coordinates_from_required_images(name, coordinates):
    row = list_modules().loc[("encoder", name)]
    info = describe_module(name)

    assert row["inputs"] == "image"
    assert info.inputs == ("image",)
    assert info.opt_inputs == coordinates
    assert row["opt_inputs"] == ", ".join(coordinates)
    assert ", ".join(coordinates) in repr(info)
