import kornia.augmentation as K
import pytest
import torch
from jsonargparse import ArgumentParser

from geosave.ml.torch import ImageAugmenter


def test_nested_sequence_from_yaml_applies_only_one_of_two_flips():
    parser = ArgumentParser()
    parser.add_class_arguments(ImageAugmenter, "augmenter")
    config = parser.parse_string("""
augmenter:
  augmentations:
    - class_path: geosave.ml.torch.create_augmentation_sequence
      init_args:
        random_apply: 1
        augmentations:
          - class_path: kornia.augmentation.RandomHorizontalFlip
            init_args: {p: 1.0}
          - class_path: kornia.augmentation.RandomVerticalFlip
            init_args: {p: 1.0}
""")
    augment = parser.instantiate_classes(config).augmenter
    image = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
    pixels, labels = augment(image, image[:, 0].long(), data_keys=["input", "mask"])

    assert torch.equal(pixels, image.flip(-1)) or torch.equal(pixels, image.flip(-2))
    assert torch.equal(labels, pixels[:, 0].long())


def test_data_keys_keep_boxes_keypoints_and_classes_aligned_with_the_image():
    augment = ImageAugmenter([K.RandomHorizontalFlip(p=1.0)])
    image = torch.arange(32, dtype=torch.float32).reshape(1, 1, 4, 8)
    corners = torch.tensor([[[[1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [1.0, 3.0]]]])
    xyxy = torch.tensor([[[1.0, 1.0, 3.0, 3.0]]])
    xywh = torch.tensor([[[1.0, 1.0, 3.0, 3.0]]])
    points = torch.tensor([[[1.0, 2.0]]])
    classes = torch.tensor([4])

    pixels, boxes, bounds, sizes, landmarks, labels = augment(
        image,
        corners,
        xyxy,
        xywh,
        points,
        classes,
        data_keys=["input", "bbox", "bbox_xyxy", "bbox_xywh", "keypoints", "class"],
    )

    torch.testing.assert_close(pixels, image.flip(-1))
    torch.testing.assert_close(boxes, corners + torch.tensor([3.0, 0.0]))
    torch.testing.assert_close(bounds, torch.tensor([[[4.0, 1.0, 6.0, 3.0]]]))
    torch.testing.assert_close(sizes, torch.tensor([[[4.0, 1.0, 3.0, 3.0]]]))
    torch.testing.assert_close(landmarks, torch.tensor([[[6.0, 2.0]]]))
    torch.testing.assert_close(labels, classes)


def test_the_first_tensor_must_be_an_image():
    augmentation = ImageAugmenter([])

    with pytest.raises(ValueError, match="input"):
        augmentation(torch.zeros(1, 4, 4), data_keys=["mask"])


def test_temporal_inputs_and_labels_keep_their_axes_after_a_joint_crop():
    augmentation = ImageAugmenter([K.CenterCrop(size=(4, 4))])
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
        K.RandomRotation(degrees=(45, 45), p=1.0),
        K.RandomPerspective(distortion_scale=0.8, p=1.0),
        K.RandomAffine(degrees=(45, 45), p=1.0),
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
