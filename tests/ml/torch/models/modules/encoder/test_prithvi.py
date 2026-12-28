from pathlib import Path

import numpy as np
import pytest
import torch
from tensordict import TensorDict
from terratorch.registry import BACKBONE_REGISTRY
from torch import nn

from geosave.geodata.raster.torch.geotensor import GeoTensor
from geosave.ml.torch import ModelBuilder
from geosave.ml.torch.models.modules.encoder.prithvi import Prithvi, PrithviTL
from tests.geodata.raster.conftest import optical


def test_prithvi_tl_geotensor_matches_native_coordinates():
    encoder = PrithviTL(
        weights="prithvi_eo_v2_tiny_tl",
        bands=["RED", "NIR_NARROW"],
        input_size=32,
        num_frames=2,
    )
    model = ModelBuilder().add("encoder", encoder).build().eval()
    raster = optical(shape=(32, 32)).astype("float32").to_dataarray("band")
    image = GeoTensor.stack([raster.gs.to_tensor()])
    temporal = torch.tensor([[[2024.0, 0.0], [2024.0, 31.0]]])
    location = image.centroid

    with torch.inference_mode():
        expected = encoder(
            image.tensor, temporal_coords=temporal, location_coords=location
        )
        result = model(TensorDict(image=image, batch_size=[1]))
        native = model(
            image=image.tensor, temporal_coords=temporal, location_coords=location
        )
        inputs = TensorDict(
            image=image.tensor,
            temporal_coords=temporal,
            location_coords=location,
            batch_size=[1],
        )
        routed = model(inputs)

    assert model.required_in_keys == ["image"]
    with pytest.raises(ValueError, match="requires an image"):
        model(temporal_coords=temporal)
    for actual, value in zip(native, expected, strict=True):
        torch.testing.assert_close(actual.to_pytree(), value.to_pytree())

    for key, value in zip(encoder.out_keys, expected, strict=True):
        torch.testing.assert_close(routed[key].to_pytree(), value.to_pytree())
        torch.testing.assert_close(result[key].to_pytree(), value.to_pytree())


def test_named_bands_keep_their_pretrained_patch_embedding(tmp_path: Path) -> None:
    pretrained = PrithviTL(weights="prithvi_eo_v2_tiny_tl", input_size=32)
    checkpoint = tmp_path / "prithvi.pt"
    torch.save(pretrained.model.state_dict(), checkpoint)

    encoder = PrithviTL(
        weights="prithvi_eo_v2_tiny_tl",
        pretrained=True,
        checkpoint_path=str(checkpoint),
        bands=["BLUE", "GREEN", "RED", "NIR_NARROW", "elevation"],
        input_size=32,
    )

    # Patch-embedding columns follow the pretrained order BLUE, GREEN, RED, NIR_NARROW, SWIR_1, SWIR_2.
    weight = encoder.model.patch_embed.proj.weight
    source = pretrained.model.patch_embed.proj.weight
    assert weight.shape[1] == 5
    assert torch.equal(weight[:, :4], source[:, :4])
    assert not torch.equal(weight[:, 4], source[:, 4])


class PatchEmbed(nn.Module):
    patch_size = (1, 2, 2)


class Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(2.0))
        self.out_channels = [3] * 12
        self.patch_embed = PatchEmbed()
        self.received: torch.Tensor | None = None
        self.context: dict[str, torch.Tensor | None] = {}

    def forward(
        self, image: torch.Tensor, **context: torch.Tensor | None
    ) -> list[torch.Tensor]:
        return self.forward_features(image, **context)

    def forward_features(
        self, image: torch.Tensor, **context: torch.Tensor | None
    ) -> list[torch.Tensor]:
        self.received = image
        self.context = context
        return [image.flatten(2).transpose(1, 2) * self.scale]

    def prepare_features_for_image_model(
        self, features: list[torch.Tensor]
    ) -> list[torch.Tensor]:
        return features


@pytest.mark.parametrize("encoder", [Prithvi, PrithviTL])
@pytest.mark.parametrize("temporal", [False, True])
def test_prithvi_reorders_geodata_temporal_pixels(
    monkeypatch: pytest.MonkeyPatch,
    encoder: type[Prithvi] | type[PrithviTL],
    temporal: bool,
) -> None:
    backbone = Backbone()

    def build(*args: object, **kwargs: object) -> Backbone:
        return backbone

    monkeypatch.setattr(BACKBONE_REGISTRY, "build", build)
    model = encoder(out_indices=[0], num_frames=2 if temporal else 1)
    shape = (2, 2, 3, 4, 4) if temporal else (2, 3, 4, 4)
    image = torch.arange(np.prod(shape).item(), dtype=torch.float32).reshape(shape)
    expected = image.transpose(1, 2) if temporal else image
    if isinstance(model, PrithviTL):
        frames = 2 if temporal else 1
        model(
            image,
            temporal_coords=torch.tensor([[[2024.0, 365.0]] * frames] * 2),
            location_coords=torch.tensor([[51.0, 11.0]] * 2),
        )
        # Native coordinates pass through unchanged.
        torch.testing.assert_close(
            backbone.context["temporal_coords"],
            torch.tensor([[[2024.0, 365.0]] * frames] * 2),
        )
        assert backbone.context["location_coords"] is not None
        assert backbone.context["location_coords"].shape == (2, 2)
    else:
        model(image)
    torch.testing.assert_close(backbone.received, expected)


@pytest.mark.parametrize("encoder", [Prithvi, PrithviTL])
def test_without_transpose_time_band_a_series_reaches_prithvi_unchanged(
    monkeypatch: pytest.MonkeyPatch, encoder: type[Prithvi] | type[PrithviTL]
) -> None:
    backbone = Backbone()

    def build(*args: object, **kwargs: object) -> Backbone:
        return backbone

    monkeypatch.setattr(BACKBONE_REGISTRY, "build", build)
    model = encoder(out_indices=[0], num_frames=2, transpose_time_band=False)
    # Already in Prithvi's order: (batch, band, time, y, x).
    image = torch.arange(2 * 3 * 2 * 4 * 4, dtype=torch.float32).reshape(2, 3, 2, 4, 4)
    model(image)

    torch.testing.assert_close(backbone.received, image)
