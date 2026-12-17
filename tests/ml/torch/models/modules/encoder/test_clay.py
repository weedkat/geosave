import pytest
import torch
from torch.utils.data import default_collate

from geosave.geodata.raster.context.readers import read_context
from geosave.ml.torch.models.composition.model import Model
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
    model = Model.from_config(
        {
            "modules": {
                "encoder": {
                    "class_path": "geosave.ml.torch.models.modules.Clay",
                    "init_args": {
                        "weights": "clay_v15_tiny",
                        "in_channels": 2,
                        "input_size": 32,
                        "waves": [0.49, 0.665],
                        "gsd": 10.0,
                    },
                },
                "decoder": {"class_path": "geosave.ml.torch.models.modules.Unet"},
                "head": {
                    "class_path": "geosave.ml.torch.models.modules.DenseHead",
                    "init_args": {"out_channels": 2},
                },
            },
            "selected_out_keys": ["logits"],
        }
    ).eval()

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
    model = Model({"model": encoder}).eval()
    frame = scene.isel(time=[0])
    context = read_context({"image": frame}, model.context)
    batch = default_collate([{"image": frame.gs.to_tensor(), **context}])

    with torch.inference_mode():
        pyramid, _ = model(
            image=batch["image"][:, 0],
            centroid=batch["centroid"],
            week=batch["week"],
            hour=batch["hour"],
        )

    assert pyramid.to_pytree()[0].shape[0] == 1
    frames = scene
    context = read_context({"image": frames}, model.context)
    batch = default_collate([{"image": frames.gs.to_tensor(), **context}])
    with pytest.raises(ValueError, match="single frame"):
        model(
            image=batch["image"][:, 0],
            centroid=batch["centroid"],
            week=batch["week"],
            hour=batch["hour"],
        )
