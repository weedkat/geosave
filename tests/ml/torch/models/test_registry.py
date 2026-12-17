"""A Registry selects module classes by case-insensitive name."""

import pytest

from geosave.ml.torch import Module, models
from geosave.ml.torch.models.composition.published import Published
from geosave.ml.torch.models.registry import Registry


class Encoder(Module):
    in_keys = ["image"]
    out_keys = ["pyramid"]

    channels: Published[int]

    def __init__(self, channels: int, depth: int = 2, pretrained: bool = True) -> None:
        super().__init__()
        self.channels = channels
        self.depth = depth


class Decoder(Module):
    in_keys = ["pyramid"]
    out_keys = ["feature_map"]

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels


def test_registered_names_ignore_case_and_guide_failed_lookups():
    registry = Registry()
    registry.register("Tiny")(Encoder)

    assert registry["TINY"] is Encoder
    assert registry["tiny"] is Encoder
    with pytest.raises(KeyError, match="tiny"):
        registry["absent"]


def test_redefining_a_registered_class_replaces_it():
    # A notebook cell run twice defines a new class of the same name and module.
    registry = Registry()

    def define() -> type[Module]:
        class Encoder(Module):
            in_keys = ["image"]
            out_keys = ["pyramid"]

        return registry.register("tiny")(Encoder)

    define()
    second = define()

    assert registry["tiny"] is second


def test_another_class_under_a_taken_name_is_refused():
    registry = Registry()
    registry.register("tiny")(Encoder)

    with pytest.raises(TypeError, match="tiny"):
        registry.register("tiny")(Decoder)


def test_registered_components_use_public_paths_in_model_configs():
    assert models.ENCODER.config("Small_CNN", in_channels=4) == {
        "class_path": "geosave.ml.torch.models.modules.SmallCNN",
        "init_args": {"in_channels": 4},
    }
    assert models.DECODER.class_path("unet") == "geosave.ml.torch.models.modules.Unet"
    assert (
        models.HEAD.class_path("dense") == "geosave.ml.torch.models.modules.DenseHead"
    )
