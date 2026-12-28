"""Training crops and evaluation chips on materialized model inputs."""

import geosave as gs
from tests.geodata.raster.scene import build_scene


def test_random_crop_keeps_images_labels_and_context_together(torch):
    from tensordict import TensorDict

    scene = build_scene()
    image = scene.to_dataarray("band").gs.to_tensor()
    labels = scene.red.isel(time=0).gs.to_tensor()
    inputs = TensorDict(
        {"image": image, "labels": labels, "sensor": torch.tensor(7)}, batch_size=[]
    )

    crop = gs.random_crop(inputs, (4, 5), seed=13)
    expected = gs.random_crop(labels, (4, 5), seed=13)
    torch.testing.assert_close(crop["labels"].tensor, expected.tensor)
    torch.testing.assert_close(crop["image"].tensor[0, 0], expected.tensor)
    assert crop["image"].geobox == crop["labels"].geobox == expected.geobox
    assert crop["image"].tensor.shape[-2:] == (4, 5)
    torch.testing.assert_close(crop["image"].time, image.time)
    assert crop["sensor"].item() == 7


def test_disjoint_chips_keep_the_batch_and_drop_padding_on_merge(torch):
    from tensordict import TensorDict

    scene = build_scene().to_dataarray("band")
    images = torch.stack([scene.isel(time=i).gs.to_tensor() for i in (0, 1)])
    inputs = TensorDict(
        {"image": images, "sensor": torch.tensor([3, 4])}, batch_size=[2]
    )
    chipper = gs.TensorChipper(inputs, size=6)
    assert chipper.locations == [(0, 0), (0, 6), (6, 0), (6, 6)]

    corner = chipper[3]
    assert corner.batch_size == images.batch_size
    torch.testing.assert_close(corner["sensor"], inputs["sensor"])
    chip = corner["image"]
    assert chip.tensor.shape == (2, 2, 6, 6)
    torch.testing.assert_close(chip.tensor[..., -1, -1], images.tensor[..., 7, 7])
    assert chip[0].geobox[:4, :4] == images[0].geobox[6:, 6:]
    torch.testing.assert_close(chip.time, images.time)

    merger = gs.TensorMerger(chipper, window="hann")
    for index, inputs in enumerate(chipper):
        merger.add(index, inputs["image"].tensor)
    torch.testing.assert_close(merger.merge(), images.tensor, rtol=0, atol=0)


def test_hann_blends_overlapping_logits_on_the_source_grid(torch):
    image = build_scene().isel(time=0).to_dataarray("band").gs.to_tensor()
    chipper = gs.TensorChipper(image, size=6, overlap=0.5)
    merger = gs.TensorMerger(chipper, window="hann")
    for index in range(len(chipper)):
        logits = torch.full((2, 6, 6), index, dtype=torch.float16)
        merger.add(index, logits)

    result = merger.merge()
    assert result.shape == (2, 10, 10)
    assert result.dtype == torch.float32
    assert result.isfinite().all()
    # Left and right chips predict 0 and 1. Each dominates near its centre.
    assert result[0, 2, 3] < 0.01
    assert result[0, 2, 4] == 0.5
    assert result[0, 2, 5] > 0.99
