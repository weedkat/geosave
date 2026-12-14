import pytest
import torch

from geosave.ml.torch.transforms.augmenter import ImageAugmenter


def test_yaml_configuration_builds_native_joint_augmentation():
    config = [{"name": "RandomHorizontalFlip", "init_args": {"p": 1.0}}]
    augmentation = ImageAugmenter(config)
    image = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
    pixels, labels = augmentation(image, image.clone(), data_keys=["input", "mask"])
    torch.testing.assert_close(pixels, image.flip(-1))
    torch.testing.assert_close(labels, image.flip(-1))
    assert config == [{"name": "RandomHorizontalFlip", "init_args": {"p": 1.0}}]


def test_nested_yaml_configuration_builds_each_transform_from_its_arguments():
    augmentation = ImageAugmenter(
        [
            {
                "name": "AugmentationSequential",
                "augmentations": [
                    {"name": "RandomCrop", "init_args": {"size": (4, 4)}}
                ],
            }
        ],
    )
    (image,) = augmentation(torch.ones(1, 2, 6, 6), data_keys=["input"])
    assert image.shape == (1, 2, 4, 4)


def test_native_boxes_flip_with_the_image():
    augmentation = ImageAugmenter(
        [{"name": "RandomHorizontalFlip", "init_args": {"p": 1.0}}],
    )
    image = torch.zeros(1, 1, 4, 8)
    xyxy = torch.tensor([[[1.0, 1.0, 3.0, 3.0]]])

    _, boxes = augmentation(image, xyxy, data_keys=["input", "bbox_xyxy"])

    torch.testing.assert_close(boxes, torch.tensor([[[4.0, 1.0, 6.0, 3.0]]]))


def test_the_first_tensor_must_be_an_image():
    augmentation = ImageAugmenter([])

    with pytest.raises(ValueError, match="input"):
        augmentation(torch.zeros(1, 4, 4), data_keys=["mask"])


def test_temporal_inputs_and_labels_keep_their_axes_after_a_joint_crop():
    augmentation = ImageAugmenter(
        [{"name": "CenterCrop", "init_args": {"size": (4, 4)}}]
    )
    image = torch.arange(2 * 3 * 2 * 8 * 8, dtype=torch.float32).reshape(2, 3, 2, 8, 8)
    dem = torch.arange(2 * 8 * 8, dtype=torch.float32).reshape(2, 1, 8, 8)
    labels = dem[:, 0].long()

    pixels, elevation, target = augmentation(
        image, dem, labels, data_keys=["input", "input", "mask"]
    )

    torch.testing.assert_close(pixels, image[..., 2:6, 2:6])
    torch.testing.assert_close(elevation, dem[..., 2:6, 2:6])
    torch.testing.assert_close(target, labels[..., 2:6, 2:6])


@pytest.mark.parametrize(
    "augmentation",
    [
        {"name": "RandomRotation", "init_args": {"degrees": (45, 45), "p": 1.0}},
        {"name": "RandomPerspective", "init_args": {"distortion_scale": 0.8, "p": 1.0}},
        {"name": "RandomAffine", "init_args": {"degrees": (45, 45), "p": 1.0}},
    ],
)
def test_label_pixels_a_spatial_transform_invents_take_the_mask_fill(augmentation):
    image = torch.rand(2, 2, 16, 16)
    labels = torch.ones(2, 16, 16, dtype=torch.int64)
    labels[:, 7:9, 7:9] = 0

    _, augmented = ImageAugmenter([augmentation], mask_fill=255)(
        image, labels, data_keys=["input", "mask"]
    )

    assert set(augmented.unique().tolist()) == {0, 1, 255}
    assert augmented.dtype == torch.int64
