import pytest

from geosave.ml import Stack
from tests.geodata.raster.sampling.conftest import build_scene


def test_stack_replaces_only_the_input_named_as_output():
    optical = build_scene()
    radar = optical.rename(red="VV", nir="VH")
    rasters = {"s2": optical, "s1": radar}

    result = Stack(inputs=["s2", "s1"], output="s1")(rasters)

    assert result["s2"] is optical
    assert result["s1"].name == "s1"
    assert result["s1"].band.values.tolist() == ["red", "nir", "VV", "VH"]
    assert rasters["s1"] is radar


def test_stack_refuses_ambiguous_targets_and_unaligned_observations():
    optical = build_scene()
    radar = optical.rename(red="VV", nir="VH").isel(time=slice(1, None))
    rasters = {"s2": optical, "s1": radar, "dem": build_scene(times=None).red}

    data = rasters

    with pytest.raises(KeyError, match="'s3'"):
        Stack(output="image", inputs=["s2", "s3"])(data)

    with pytest.raises(ValueError, match="'dem'"):
        Stack(output="dem", inputs=["s2"])(data)

    with pytest.raises(ValueError, match="matching dimensions"):
        Stack(output="image", inputs=["s2", "dem"])(data)

    with pytest.raises(ValueError, match="time"):
        Stack(output="image", inputs=["s2", "s1"])(data)
