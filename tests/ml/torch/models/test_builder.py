"""Published values belong to one model construction."""

from collections.abc import Sequence

from geosave.ml.torch import ModelBuilder, Module
from geosave.ml.torch.models.modules import DenseHead, SmallCNN, Unet


def test_published_arguments_reach_later_constructors_and_reset_between_builds():
    model = (
        ModelBuilder()
        .add("encoder", SmallCNN, input_size=64, width=8)
        .add("decoder", Unet, decoder_channels=(32, 16, 8, 4))
        .add("head", DenseHead, out_channels=3)
        .build()
    )
    assert isinstance(model, Module)
    assert model.config["modules"]["decoder"]["init_args"]["pyramid_channels"] == [
        8,
        16,
        32,
        64,
    ]
    assert model.config["modules"]["head"]["init_args"]["feature_channels"] == 4
    assert model["head"].input_size == (64, 64)

    other = (
        ModelBuilder()
        .add("head", DenseHead, feature_channels=4, out_channels=3)
        .build()
    )
    assert other["head"].input_size is None


def test_explicit_arguments_override_published_values_even_when_none():
    builder = ModelBuilder().add("encoder", SmallCNN, input_size=64)
    assert builder.published["input_size"] == 64
    model = builder.add(
        "head",
        DenseHead,
        feature_channels=4,
        out_channels=3,
        input_size=None,
    ).build()
    assert model["head"].input_size is None


def test_published_values_are_matched_by_name():
    class Decoder(Module):
        in_keys = ["pyramid"]
        out_keys = ["feature_map"]

        def __init__(self, pyramid_channels: Sequence[int]):
            super().__init__()
            self.channels = tuple(pyramid_channels)

    builder = ModelBuilder().add("encoder", SmallCNN, width=8)
    builder.add("decoder", Decoder)
    decoder = builder.modules["decoder"]
    assert isinstance(decoder, Decoder)
    assert decoder.channels == (8, 16, 32, 64)
    assert builder.build()["decoder"] is decoder


def test_only_published_settings_reach_later_modules():
    builder = ModelBuilder()
    builder.add("encoder", SmallCNN, width=8, input_size=64, shared_unit="m")
    builder.add("decoder", Unet, decoder_channels=(32, 16, 8, 4))
    builder.add("head", DenseHead, out_channels=3)
    model = builder.build()

    assert model["encoder"].init_args == {"width": 8, "input_size": 64}
    assert model["head"].input_size == (64, 64)
    assert model["head"].shared_unit is None
