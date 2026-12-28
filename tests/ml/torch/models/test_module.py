"""Native modules and wrapped networks use their own forward methods."""

import pytest
import torch

from geosave.ml.torch import Module


def test_composition_shares_the_supplied_network_and_its_gradients():
    network = torch.nn.Linear(2, 2, bias=False)
    torch.nn.init.eye_(network.weight)
    projection = Module(network, in_keys=["image"], out_keys=["features"])
    model = Module({"projection": projection})
    assert model["projection"] is projection
    with pytest.raises(TypeError, match="init_args"):
        model.to_config()

    image = torch.ones(1, 2)
    features = model(image=image)
    torch.testing.assert_close(features, image)

    features.sum().backward()
    torch.testing.assert_close(network.weight.grad, torch.ones_like(network.weight))


def test_native_module_requires_forward():
    class Incomplete(Module):
        in_keys = ["image"]
        out_keys = ["features"]

    with pytest.raises(NotImplementedError, match="Incomplete.*forward"):
        Incomplete()(torch.ones(1, 2))


def test_module_recipe_rebuilds_positional_arguments_without_weights():
    from geosave.ml.torch.models.modules import SmallCNN

    encoder = SmallCNN(4, width=8)
    restored = Module.from_config(encoder.to_config())

    assert isinstance(restored, SmallCNN)
    assert restored.to_config() == encoder.to_config()
    assert restored.pyramid_channels == [8, 16, 32, 64]
    assert next(restored.parameters()) is not next(encoder.parameters())


def test_standalone_module_releases_and_accepts_a_tensor_dict_pyramid(tmp_path):
    from tensordict import TensorDict

    from geosave.ml.torch.models.modules import ClassificationHead

    head = ClassificationHead(3, [4]).eval()
    pyramid = TensorDict.from_pytree(
        [torch.rand(2, 4, 3, 3)], batch_size=torch.Size([2])
    )
    expected = head(pyramid)

    head.save_pretrained(tmp_path)
    restored = Module.from_pretrained(tmp_path, local_files_only=True).eval()

    assert isinstance(restored, ClassificationHead)
    assert restored.required_in_keys == ["pyramid"]
    torch.testing.assert_close(restored(pyramid=pyramid), expected)
