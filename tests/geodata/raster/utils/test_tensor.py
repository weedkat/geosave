import pytest

from geosave.geodata.raster.context.readers import read_context
from geosave.geodata.raster.utils.tensor import as_tensors
from geosave.geodata.raster.context.spatial import read_centroid
from geosave.geodata.raster.sampling.chipper import RasterChipper
from tests.geodata.raster.conftest import optical
from tests.geodata.raster.sampling.conftest import build_scene

UTM = "EPSG:32633"


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [
        ("float32", "float32"),
        ("bfloat16", "bfloat16"),
    ],
)
def test_to_tensor_casts_to_a_named_or_torch_dtype(torch, dtype, expected) -> None:
    dtype = dtype if dtype == "float32" else getattr(torch, dtype)
    expected = getattr(torch, expected)
    assert optical().gs.to_tensor(dtype=dtype).dtype is expected
    assert optical().B04.gs.to_tensor(dtype=dtype).dtype is expected


def test_pixels_convert_to_one_tensor(torch):
    for raster in [optical(), optical().B04]:
        assert isinstance(raster.gs.to_tensor(), torch.Tensor)


def test_chip_context_uses_the_chip_grid(torch):
    image = build_scene(times=None).gs.to_array().astype("float64")
    chipper = RasterChipper(image, size=4, overlap=1)
    chip = chipper[5]
    pixels = chip.gs.to_tensor()
    context = as_tensors(read_context(chip, {"centroid": read_centroid}))

    assert pixels.dtype == torch.float64
    torch.testing.assert_close(pixels, chip.gs.to_tensor())
    torch.testing.assert_close(
        context["centroid"], torch.as_tensor(read_centroid(chip))
    )
