"""The raster dataset prepares images with the preprocessor and remaps label codes."""

import numpy as np
import pytest
from odc.geo.geobox import GeoBox

from geosave.geodata.io import write_cog
from geosave.ml.pipeline.preprocessing.steps.mask_and_scale import MaskAndScale
from geosave.ml.pipeline.preprocessing.preprocessor import Preprocessor
from geosave.ml.torch.tasks.segmentation.supervised.dataset import (
    RasterDataset,
    RasterTileDataset,
)
from tests.conftest import build_dataset

BANDS = ["B02", "B03", "B04", "B08"]
GRID = GeoBox.from_bbox((0, 0, 80, 80), crs="EPSG:32633", resolution=10)


def write_pair(folder, codes, *, nodata=None, label_grid=GRID):
    image = build_dataset(
        {band: (("y", "x"), np.full((8, 8), 2000, dtype="uint16")) for band in BANDS},
        GRID,
    )
    for variable in image.data_vars.values():
        variable.attrs.update(scale_factor=0.0001, add_offset=0.0)
    labels = build_dataset({"code": (("y", "x"), codes)}, label_grid, nodata=nodata)
    write_cog(image, folder / "image.tif")
    write_cog(labels, folder / "label.tif")
    return [str(folder / "image.tif")], [str(folder / "label.tif")]


def build_rasters(images, targets, **changes) -> RasterDataset:
    """Return a RasterDataset with every argument stated, as the YAML config states it."""
    arguments = {
        "images": images,
        "targets": targets,
        "preprocessor": Preprocessor([MaskAndScale()]),
        "remap": {0: 0, 1: 1, 255: 255},
        "ignore_index": 255,
        "context": None,
    }
    arguments.update(changes)
    return RasterDataset(**arguments)


def test_a_raster_pair_reads_as_reflectance_and_class_ids(tmp_path):
    codes = np.eye(8, dtype="uint8")
    codes[0, 0] = 255
    images, targets = write_pair(tmp_path, codes)

    sample = build_rasters(
        images,
        targets,
        context={"transform": "transform", "crs": "crs", "centroid": "centroid"},
    )[0]

    inputs, target = sample
    assert inputs["image"].shape == (4, 8, 8)
    assert np.allclose(inputs["image"].numpy(), 0.2)
    np.testing.assert_array_equal(target.numpy(), codes)
    assert inputs["crs"].item() == 32633
    assert inputs["centroid"].shape == (2,)


def test_a_tile_reads_as_its_prepared_tree_and_class_ids_on_one_grid(tmp_path):
    codes = np.zeros((8, 8), dtype="uint8")
    codes[0, 0] = 1
    images, targets = write_pair(tmp_path, codes)
    tiles = RasterTileDataset(
        images,
        targets,
        preprocessor=Preprocessor([MaskAndScale()]),
        remap={0: 0, 1: 1, 255: 255},
        ignore_index=255,
    )

    tile, labels = tiles[0]

    assert list(tile.children) == ["image"]
    assert labels.gs.geobox == tile["image"].gs.to_dataset().gs.geobox
    assert labels.dtype == np.int64
    assert labels.values[0, 0] == 1


def test_remap_merges_codes_and_ignores_untrained_ones(tmp_path):
    codes = np.full((8, 8), 10, dtype="uint8")
    codes[0, :4] = [10, 20, 30, 0]
    images, targets = write_pair(tmp_path, codes)

    _, target = build_rasters(images, targets, remap={0: 255, 10: 0, 20: 1, 30: 1})[0]

    np.testing.assert_array_equal(target[0, :4].numpy(), [0, 1, 1, 255])


def test_a_code_remap_does_not_list_is_refused(tmp_path):
    codes = np.full((8, 8), 7, dtype="uint8")
    images, targets = write_pair(tmp_path, codes)

    with pytest.raises(ValueError, match=r"\[7\]"):
        build_rasters(images, targets)[0]


def test_geospatial_nodata_is_ignored_even_where_remap_names_its_code(tmp_path):
    codes = np.zeros((8, 8), dtype="uint8")
    codes[0, 0] = 1
    images, targets = write_pair(tmp_path, codes, nodata=1)

    _, target = build_rasters(images, targets)[0]

    assert target[0, 0].item() == 255
    assert target[1, 1].item() == 0


def test_a_target_off_the_image_grid_is_refused(tmp_path):
    shifted = GeoBox.from_bbox((10, 0, 90, 80), crs="EPSG:32633", resolution=10)
    images, targets = write_pair(
        tmp_path, np.zeros((8, 8), dtype="uint8"), label_grid=shifted
    )

    with pytest.raises(ValueError, match="grid"):
        build_rasters(images, targets)[0]
