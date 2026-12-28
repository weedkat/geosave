import pytest
import torch

from geosave.geodata.raster.torch.geotensor import GeoTensor
from geosave.ml.torch import ModelBuilder
from geosave.ml.torch.models.modules.encoder import clay
from geosave.typing import Dataset


def test_local_checkpoint_needs_no_published_model_source(tmp_path, monkeypatch):
    # A small real module isolates checkpoint selection from backbone construction.
    monkeypatch.setattr(
        "terratorch.models.backbones.clay_v15.model.Encoder",
        lambda **kwargs: torch.nn.Linear(2, 2),
    )

    def download(**kwargs):
        pytest.fail("an explicit checkpoint must not access the Hub")

    monkeypatch.setattr(clay, "hf_hub_download", download)
    expected = torch.nn.Linear(2, 2)
    path = tmp_path / "clay.ckpt"
    torch.save(
        {
            "state_dict": {
                **{
                    f"model.encoder.{name}": value
                    for name, value in expected.state_dict().items()
                },
                "model.decoder.unused": torch.zeros(1),
            }
        },
        path,
    )

    loaded = clay.build_clay(
        "clay_v15_tiny", pretrained=True, checkpoint_path=str(path)
    )
    for name, value in expected.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], value)


def test_the_head_resizes_logits_to_the_chip_the_encoder_reads():
    from geosave.ml.torch.models.modules import DenseHead, Unet

    model = (
        ModelBuilder()
        .add(
            "encoder",
            clay.Clay,
            weights="clay_v15_tiny",
            in_channels=2,
            input_size=32,
            waves=[0.49, 0.665],
            gsd=10.0,
        )
        .add("decoder", Unet)
        .add("head", DenseHead, out_channels=2)
        .build()
        .eval()
    )

    with torch.inference_mode():
        logits = model(image=torch.zeros(1, 2, 32, 32))

    assert logits.shape == (1, 2, 32, 32)


def test_clay_tl_reads_one_frames_centroid_week_and_hour(scene: Dataset) -> None:
    encoder = clay.ClayTL(
        weights="clay_v15_tiny",
        in_channels=1,
        input_size=8,
        waves=[0.665],
        gsd=10.0,
    ).eval()
    model = ModelBuilder().add("model", encoder).build().eval()
    series = scene.to_dataarray("band")
    image = GeoTensor.stack([series.isel(time=[0]).gs.to_tensor()])
    time = torch.stack([image.week[:, 0], image.hour[:, 0]], dim=-1).float()

    with torch.inference_mode():
        pyramid, _ = model(image=image.tensor[:, 0], time=time, latlon=image.centroid)
        from_grid, _ = model(image=image)

    assert pyramid.to_pytree()[0].shape[0] == 1
    torch.testing.assert_close(from_grid.to_pytree(), pyramid.to_pytree())
    with pytest.raises(ValueError, match="single frame"):
        model(image=GeoTensor.stack([series.gs.to_tensor()]))
