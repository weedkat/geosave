import pytest
import torch
from tensordict import TensorDict

from geosave.ml.torch.models.modules.decoder.dpt import DPT


def test_add_readout_uses_the_mean_of_cls_and_register_tokens():
    decoder = DPT(
        pyramid_channels=[8] * 4,
        pyramid_strides=[16] * 4,
        readout="add",
        intermediate_channels=(8, 8, 8, 8),
        fusion_channels=8,
    ).eval()
    pyramid = [torch.zeros(1, 8, 4, 4) for _ in range(4)]
    prefix = torch.arange(5.0).reshape(1, 5, 1).expand(1, 5, 8)

    with torch.inference_mode():
        actual = decoder(
            pyramid=TensorDict.from_pytree(pyramid, batch_size=torch.Size([1])),
            prefix_tokens=TensorDict.from_pytree(
                [prefix] * 4, batch_size=torch.Size([1])
            ),
        )
        expected = decoder(
            pyramid=TensorDict.from_pytree(
                [features + 2 for features in pyramid], batch_size=torch.Size([1])
            ),
            prefix_tokens=TensorDict.from_pytree(
                [torch.zeros_like(prefix)] * 4, batch_size=torch.Size([1])
            ),
        )

    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("stride", [14, 16])
def test_patch_features_produce_half_resolution_with_gradients(stride):
    decoder = DPT(
        pyramid_channels=[8] * 4,
        pyramid_strides=[stride] * 4,
        readout="ignore",
        intermediate_channels=(8, 8, 8, 8),
        fusion_channels=8,
    )
    pyramid = [torch.randn(1, 8, 16, 16, requires_grad=True) for _ in range(4)]
    batch = TensorDict.from_pytree(
        {
            "pyramid": pyramid,
            "prefix_tokens": [torch.randn(1, 1, 8) for _ in range(4)],
        },
        batch_size=torch.Size([1]),
    )

    output = decoder(batch)["feature_map"]

    assert output.shape == (1, 8, 16 * stride // 2, 16 * stride // 2)
    output.square().mean().backward()
    for feature in pyramid:
        assert feature.grad is not None
        assert torch.isfinite(feature.grad).all()
        assert feature.grad.abs().sum() > 0
