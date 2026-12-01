"""ModelChain runs modules in written order over a graph of named values."""

from __future__ import annotations

import copy
import pickle
from typing import Annotated

import pytest
import torch
import torch.nn as nn

from geosave.ml.torch.model.chain.chain import ModelChain
from geosave.ml.torch.model.chain.spec import ModuleSpec

Features = Annotated[torch.Tensor, "features"]
Decoded = Annotated[torch.Tensor, "decoded"]


class Encode(nn.Module):
    returns = ("features",)

    def forward(self, image: torch.Tensor) -> Features:
        return image * 2


class Decode(nn.Module):
    returns = ("decoded",)

    def forward(self, features: Features) -> Decoded:
        return features + 1


class Head(nn.Module):
    returns = ("logits",)

    def forward(self, decoded: Decoded) -> torch.Tensor:
        return decoded.sum(0, keepdim=True)


class Split(nn.Module):
    returns = ("low", "high")

    def forward(self, image: torch.Tensor) -> tuple[Features, Features]:
        return image - 1, image + 1


class ReadHigh(nn.Module):
    returns = ("logits",)

    def forward(self, high: Features) -> torch.Tensor:
        return high * 10


@pytest.fixture
def x() -> torch.Tensor:
    return torch.arange(4, dtype=torch.float32)


def read_inputs(chain: ModelChain) -> list[tuple[str, object]]:
    inputs = []
    for parameter in chain.inputs:
        inputs.append((parameter.name, parameter.annotation))
    return inputs


def test_a_chain_calls_its_modules_in_order(x):
    chain = ModelChain(
        encoder=ModuleSpec(Encode()),
        decoder=ModuleSpec(Decode()),
        head=ModuleSpec(Head()),
    )

    assert read_inputs(chain) == [("image", torch.Tensor)]
    assert chain(image=x).tolist() == [16.0]


def test_a_module_reads_returned_values_by_name(x):
    chain = ModelChain(encoder=ModuleSpec(Split()), head=ModuleSpec(ReadHigh()))

    torch.testing.assert_close(chain(image=x), (x + 1) * 10)


def test_two_values_of_one_type_are_told_apart_by_name(x):
    class Difference(nn.Module):
        returns = ("change",)

        def forward(self, low: Features, high: Features) -> torch.Tensor:
            return high - low

    chain = ModelChain(encoder=ModuleSpec(Split()), head=ModuleSpec(Difference()))

    torch.testing.assert_close(chain(image=x), torch.full_like(x, 2.0))


def test_a_later_module_reads_an_earlier_modules_value_past_the_previous(x):
    class SkipHead(nn.Module):
        returns = ("logits",)

        def forward(self, decoded: Decoded, features: Features) -> torch.Tensor:
            return decoded + features

    chain = ModelChain(
        encoder=ModuleSpec(Encode()),
        decoder=ModuleSpec(Decode()),
        head=ModuleSpec(SkipHead()),
    )

    torch.testing.assert_close(chain(image=x), x * 4 + 1)


def test_a_later_module_reads_the_chains_inputs(x):
    class AddImage(nn.Module):
        returns = ("logits",)

        def forward(self, decoded: Decoded, image: torch.Tensor) -> torch.Tensor:
            return decoded + image

    chain = ModelChain(
        encoder=ModuleSpec(Encode()),
        decoder=ModuleSpec(Decode()),
        head=ModuleSpec(AddImage()),
    )

    assert read_inputs(chain) == [("image", torch.Tensor)]
    torch.testing.assert_close(chain(image=x), x * 3 + 1)


class Normalize(nn.Module):
    returns = ("image",)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return image - 1


def test_a_value_is_written_once():
    with pytest.raises(TypeError, match="'normalize' reads and writes image"):
        ModelChain(normalize=ModuleSpec(Normalize()), encoder=ModuleSpec(Encode()))


def test_a_renamed_output_lets_a_later_module_read_it(x):
    chain = ModelChain(
        normalize=ModuleSpec(Normalize(), outputs=("normalized",)),
        encoder=ModuleSpec(Encode(), inputs=("normalized",)),
        decoder=ModuleSpec(Decode()),
        head=ModuleSpec(Head()),
    )

    assert read_inputs(chain) == [("image", torch.Tensor)]
    assert chain(image=x).tolist() == [8.0]


def test_parallel_branches_read_their_own_chain_inputs_and_join(x):
    class Join(nn.Module):
        returns = ("features",)

        def forward(self, first: Features, second: Features) -> Features:
            return first + second

    chain = ModelChain(
        s1_encoder=ModuleSpec(Encode(), inputs=("s1",), outputs=("s1_features",)),
        s2_encoder=ModuleSpec(Encode(), inputs=("s2",), outputs=("s2_features",)),
        join=ModuleSpec(Join(), inputs=("s1_features", "s2_features")),
        decoder=ModuleSpec(Decode()),
        head=ModuleSpec(Head()),
    )

    assert read_inputs(chain) == [("s1", torch.Tensor), ("s2", torch.Tensor)]
    assert chain(s1=x, s2=x).tolist() == [28.0]
    assert 's1_encoder -->|"s1_features: features"| join' in chain.to_mermaid()


def test_two_modules_writing_one_name_are_refused():
    with pytest.raises(TypeError, match="'second' writes features, which 'first'"):
        ModelChain(first=ModuleSpec(Encode()), second=ModuleSpec(Encode()))


def test_names_must_fit_the_modules_signature():
    with pytest.raises(
        TypeError, match=r"forward parameters are \(image\); inputs names 2"
    ):
        ModuleSpec(Encode(), inputs=("s1", "s2"))
    with pytest.raises(TypeError, match=r"returns are \(low, high\); outputs names 1"):
        ModuleSpec(Split(), outputs=("low",))
    with pytest.raises(TypeError, match="repeat 'a'"):
        ModuleSpec(Split(), outputs=("a", "a"))


def test_a_bare_module_is_refused():
    with pytest.raises(TypeError, match="'encoder' is not a ModuleSpec"):
        ModelChain(encoder=Encode())  # type: ignore[arg-type]


def test_a_missing_chain_input_is_named():
    chain = ModelChain(encoder=ModuleSpec(Encode()))

    with pytest.raises(TypeError, match="needs its input 'image'"):
        chain(other=torch.ones(1))


def test_a_lone_model_runs_its_forward():
    class EndToEnd(nn.Module):
        returns = ("logits",)

        def forward(self, image: torch.Tensor) -> torch.Tensor:
            return image * 2

    chain = ModelChain(model=ModuleSpec(EndToEnd()))
    image = torch.ones(1, 2)

    assert read_inputs(chain) == [("image", torch.Tensor)]
    torch.testing.assert_close(chain(image=image), image * 2)


def test_the_first_module_reads_any_values_as_the_chains_inputs(x):
    chain = ModelChain(head=ModuleSpec(Head()))

    assert read_inputs(chain) == [("decoded", Decoded)]
    assert chain(decoded=x).tolist() == [6.0]


def test_reading_a_name_nothing_provides_is_refused():
    with pytest.raises(
        TypeError,
        match="'head' reads decoded, which no chain input or earlier module provides",
    ):
        ModelChain(encoder=ModuleSpec(Encode()), head=ModuleSpec(Head()))


def test_modules_written_out_of_order_are_refused():
    with pytest.raises(
        TypeError,
        match="'decoder' reads features, which the later module 'encoder' writes",
    ):
        ModelChain(
            decoder=ModuleSpec(Decode()),
            encoder=ModuleSpec(Encode()),
            head=ModuleSpec(Head()),
        )


def test_a_value_read_as_another_type_is_refused():
    class ReadList(nn.Module):
        returns = ("logits",)

        def forward(self, features: list[Features]) -> torch.Tensor:
            return features[0]

    with pytest.raises(
        TypeError,
        match=r"'head' reads features as list\[features\]; it holds features",
    ):
        ModelChain(encoder=ModuleSpec(Encode()), head=ModuleSpec(ReadList()))


def test_a_module_without_returns_is_refused():
    class Unnamed(nn.Module):
        def forward(self, features: Features) -> Decoded:
            return features

    with pytest.raises(TypeError, match="Unnamed declares no `returns`"):
        ModelChain(encoder=ModuleSpec(Encode()), decoder=ModuleSpec(Unnamed()))


def test_returns_naming_another_number_of_values_is_refused():
    class Miscounted(nn.Module):
        returns = ("low", "high")

        def forward(self, image: torch.Tensor) -> Features:
            return image

    with pytest.raises(
        TypeError, match="Miscounted.returns names 2 values; its forward returns 1"
    ):
        ModelChain(encoder=ModuleSpec(Miscounted()))


def test_a_forward_parameter_with_a_default_is_refused():
    class Scaled(nn.Module):
        returns = ("logits",)

        def forward(self, decoded: Decoded, scale: float = 1.0) -> torch.Tensor:
            return decoded * scale

    with pytest.raises(TypeError, match="'scale' has a default"):
        ModelChain(
            encoder=ModuleSpec(Encode()),
            decoder=ModuleSpec(Decode()),
            head=ModuleSpec(Scaled()),
        )


def test_assigning_a_module_replaces_it_in_the_chain(x):
    class Mean(nn.Module):
        returns = ("logits",)

        def forward(self, decoded: Decoded) -> torch.Tensor:
            return decoded.mean(0, keepdim=True)

    chain = ModelChain(
        encoder=ModuleSpec(Encode()),
        decoder=ModuleSpec(Decode()),
        head=ModuleSpec(Head()),
    )
    chain.head = Mean()

    assert chain(image=x).tolist() == [4.0]


class Detector(nn.Module):
    returns = ("objects",)

    def forward(self, decoded: Decoded) -> list[dict[str, torch.Tensor]]:
        return [{"boxes": decoded.reshape(1, 4), "scores": decoded[:1]}]


def test_the_last_modules_result_is_returned_unchanged(x):
    detector = Detector()
    captured = []
    detector.register_forward_hook(lambda module, args, output: captured.append(output))

    result = ModelChain(
        encoder=ModuleSpec(Encode()),
        decoder=ModuleSpec(Decode()),
        objects=ModuleSpec(detector),
    )(image=x)

    assert result is captured[0]
    torch.testing.assert_close(result[0]["boxes"], (x * 2 + 1).reshape(1, 4))


def test_repr_and_mermaid_show_the_data_flow():
    class SkipHead(nn.Module):
        returns = ("logits",)

        def forward(self, high: Features, image: torch.Tensor) -> torch.Tensor:
            return high + image

    chain = ModelChain(encoder=ModuleSpec(Split()), head=ModuleSpec(SkipHead()))

    assert "inputs: image: Tensor" in repr(chain)
    assert "  encoder: Split(image) -> low, high" in repr(chain)
    assert "  head: SkipHead(high, image) -> logits" in repr(chain)

    mermaid = chain.to_mermaid()
    assert 'input_image -->|"image: Tensor"| encoder' in mermaid
    assert 'encoder -->|"high: features"| head' in mermaid
    assert 'input_image -->|"image: Tensor"| head' in mermaid
    assert 'head --> result(["result"])' in mermaid


def test_inputs_may_be_given_by_position(x):
    chain = ModelChain(
        encoder=ModuleSpec(Encode()),
        decoder=ModuleSpec(Decode()),
        head=ModuleSpec(Head()),
    )

    assert chain(x).tolist() == chain(image=x).tolist()


class LinearEncode(nn.Module):
    returns = ("features",)

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 3)
        self.norm = nn.BatchNorm1d(3)

    def forward(self, image: torch.Tensor) -> Features:
        return self.norm(self.linear(image))


class LinearHead(nn.Module):
    returns = ("logits",)

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(3, 2)

    def forward(self, features: Features) -> torch.Tensor:
        return self.linear(features)


@pytest.fixture
def model() -> ModelChain:
    torch.manual_seed(0)
    return ModelChain(
        encoder=ModuleSpec(LinearEncode()), head=ModuleSpec(LinearHead())
    ).eval()


@pytest.fixture
def batch() -> torch.Tensor:
    return torch.rand(5, 4)


def test_a_state_dict_loads_into_a_fresh_chain(model, batch):
    fresh = ModelChain(
        encoder=ModuleSpec(LinearEncode()), head=ModuleSpec(LinearHead())
    ).eval()

    fresh.load_state_dict(model.state_dict())

    assert {
        "encoder.linear.weight",
        "encoder.norm.running_mean",
        "head.linear.bias",
    } <= set(model.state_dict())
    torch.testing.assert_close(fresh(image=batch), model(image=batch))


def test_a_deep_copy_is_an_independent_chain(model, batch):
    copied = copy.deepcopy(model)
    with torch.no_grad():
        copied.get_submodule("head.linear").bias.add_(1.0)

    torch.testing.assert_close(copied(image=batch), model(image=batch) + 1.0)


def test_a_chain_survives_pickling(model, batch):
    restored = pickle.loads(pickle.dumps(model))

    torch.testing.assert_close(restored(image=batch), model(image=batch))
